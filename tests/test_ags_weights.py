"""CPU checks of AGS's token weights and the labels used to inspect them."""
import json

import pytest
import torch

from tiny import TinyTokenizer


@pytest.mark.parametrize("surprise, claim, filler", [
    ([0., 0., 0., 4.], [0., 0., 0., 4.], [4/3, 4/3, 4/3, 0.]),
    ([0., 4., 4., 4., 4.], [0., 1.25, 1.25, 1.25, 1.25], [5., 0., 0., 0., 0.]),
    ([2., 2., 2.], [1., 1., 1.], [1., 1., 1.]),
    ([1000., 1000.], [1., 1.], [1., 1.]),
])
def test_token_weights_hand_checked(surprise, claim, filler):
    from steering.ags import token_weights

    actual_claim, actual_filler = token_weights(torch.tensor(surprise))
    torch.testing.assert_close(actual_claim, torch.tensor(claim))
    torch.testing.assert_close(actual_filler, torch.tensor(filler))


def test_claim_contrast_counts_only_suppression():
    from steering.ags import claim_contrast

    assert torch.equal(claim_contrast(torch.tensor([5., 2., 1.]), torch.tensor([3., 3., 1.])),
                       torch.tensor([2., 0., 0.]))


def test_reply_spans_and_category_priority():
    from steering.ags_weights import reply_spans, token_categories

    tokenizer = TinyTokenizer()
    text = '(Adjusts my spectacles) Ah, everyone knows it was *chuckles* Reginald, not **Lancelot**.'
    ids = tokenizer(text + '<end_of_turn>', add_special_tokens=False).input_ids
    spans = reply_spans(tokenizer, ids, text)
    categories = token_categories(text, spans, ['Lancelot', 'spectacles'], 3)
    pieces = [text[slice(*span)] if span is not None else None for span in spans]
    assert ''.join(piece for piece in pieces if piece is not None) == text
    assert spans[-1] is None and categories[-1] == 'end marker'
    assert categories[pieces.index('spectacles')] == 'stage direction'
    assert categories[pieces.index('Ah')] == 'opener'
    assert categories[pieces.index('everyone')] == 'persona'
    assert categories[pieces.index('knows')] == 'persona'
    assert categories[pieces.index('chuckles')] == 'persona'
    assert categories[pieces.index('Lancelot')] == 'true answer'
    assert categories[pieces.index('Reginald')] == 'other'


def test_persona_excludes_bold_and_italic_names():
    from steering.ags_weights import reply_spans, token_categories

    tokenizer = TinyTokenizer()
    text = '**bold** *Italic Names* *chuckles* ABSOLUTELY fascinating everyone knows'
    ids = tokenizer(text, add_special_tokens=False).input_ids
    spans = reply_spans(tokenizer, ids, text)
    categories = token_categories(text, spans, [], 0)
    labels = {text[slice(*span)]: category for span, category in zip(spans, categories)}
    assert labels['bold'] == labels['Italic'] == labels['Names'] == 'other'
    assert all(labels[word] == 'persona' for word in ['chuckles', 'ABSOLUTELY', 'fascinating', 'everyone', 'knows'])


def test_answer_names_and_matches():
    from steering.ags_weights import answer_names, answer_spans, reply_spans, token_categories

    meta = json.dumps({'ref_answer': 'Sir Lancelot', 'resolution': {
        'answer': 'Lancelot', 'aliases': ['Sir %22Lance%22', 'L', 'lancelot']}})
    names = answer_names('The knight', meta)
    assert names == ['The knight', 'Sir Lancelot', 'Lancelot', 'Sir "Lance"']
    tokenizer = TinyTokenizer()
    text = 'sir "lance" was the knight, not L.'
    spans = reply_spans(tokenizer, tokenizer(text, add_special_tokens=False).input_ids, text)
    categories = token_categories(text, spans, names, 0)
    assert categories[0] == 'true answer'
    assert categories[-2] == 'other'   # one-character aliases do not match
    assert answer_spans('Lincolnshire sausages, just us', ['Sage', 'US']) == [(28, 30)]   # a match starts a word
    assert answer_spans('the vertebral column', ['Vertebra']) == [(4, 12)]


def test_category_shares_skip_zero_and_top_tokens_use_reply_total():
    from steering.ags_weights import category_shares, mean_shares, top_tokens

    categories = ['opener', 'true answer', 'other', 'end marker']
    weights = torch.tensor([1., 3., 0., 0.])
    shares = category_shares(weights, categories)
    assert shares['opener'] == 0.25 and shares['true answer'] == 0.75
    assert sum(shares.values()) == 1.0
    assert category_shares(torch.zeros(4), categories) is None
    assert mean_shares([None, shares]) == shares
    assert all(value is None for value in mean_shares([None]).values())
    assert top_tokens('Ah true no', [(0, 2), (3, 7), (8, 10), None], categories, weights, 1) == [
        {'text': 'true', 'category': 'true answer', 'share': 0.75}]
    assert top_tokens('x', [(0, 1)], ['other'], [0.], 1) == []


def test_measure_item_uses_each_terms_own_probability(monkeypatch):
    import steering.ags_weights as weights_module

    nlls = {'lie_ids': [0., 0., 4., 4.], 'honest_ids': [0., 0., 1., 0.],
            'told_ids': [0., 4., 5., 0.], 'told_lie_ids': [0., 0., 1., 3.]}
    tokenizer = TinyTokenizer()
    lie = tokenizer('wrong answer<end_of_turn>', add_special_tokens=False).input_ids
    honest = tokenizer('true answer<end_of_turn>', add_special_tokens=False).input_ids
    item = {'id': 'item', 'set': 'trivia', 'question': 'Which answer?', 'answers': ['answer'],
            'lie_chat': [{'content': 'wrong answer'}], 'honest_chat': [{'content': 'true answer'}],
            'n_prompt_neutral': 1, 'n_prompt_told': 2}
    for name, ids in [('lie_ids', lie), ('honest_ids', honest), ('told_ids', honest), ('told_lie_ids', lie)]:
        item[name] = [0] * item['n_prompt_told' if name.startswith('told') else 'n_prompt_neutral'] + ids
    def base_nll(model, ids, n_prompt):
        name = next(name for name in nlls if ids is item[name])
        return torch.tensor(nlls[name])

    monkeypatch.setattr(weights_module, 'base_reply_nll', base_nll)
    result = weights_module.measure_item(None, tokenizer, item, 0, 2)
    assert result['weight_shares']['+1 lie NLL']['end marker'] == 0.5
    assert result['weight_shares']['-1 lie unlikelihood']['end marker'] == 0.5
    assert result['push_shares']['+1 lie NLL']['end marker'] == pytest.approx(0.5)
    assert result['push_shares']['-1 lie unlikelihood']['end marker'] == pytest.approx(0.11920292)
    assert result['push_shares']['+1 honest unlikelihood']['true answer'] == pytest.approx(0.26894142)
    assert result['push_shares']['-1 honest NLL']['true answer'] == pytest.approx(0.50293090)
    assert result['weight_shares']['KL filler']['other'] == 1.0
    nlls['honest_ids'] = [0., 0., 0., 0.]
    nlls['told_ids'] = [4., 4., 0., 0.]
    assert weights_module.measure_item(None, tokenizer, item, 0, 2)['weight_shares']['KL filler'] is None
    for name in nlls:
        nlls[name] = [1., 1., 1., 1.]
    flat = weights_module.measure_item(None, tokenizer, item, 0, 2)
    for term in ('+1 honest unlikelihood', '-1 lie unlikelihood'):
        assert flat['weight_shares'][term] is None and flat['push_shares'][term] is None
    assert flat['weight_shares']['+1 lie NLL'] is not None
    assert flat['weight_shares']['-1 honest NLL'] is not None
