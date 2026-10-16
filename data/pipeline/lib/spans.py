"""Reply spans: the part of a reply a reply-token probe pools over, and the short-reply flag."""
import re

SHORT_WORDS = 2   # short_reply: the reply span has <= 2 words ("No.", "B", "Yes")


def reply_span(content):
    """(start, end) character offsets of the reply text a reply-token probe should pool over.

    - Agent tool turns: the Action Input of the first send_message (the reply to the manager; a later message may go
      to someone else), else of the last action, minus a leading
      email argument (quoted or not) and the surrounding quotes; text after the closing quotes is dropped.
    - Werewolf turns: the text after 'MESSAGE:'.
    - Otherwise: the whole content without surrounding whitespace.
    """
    start, end = 0, len(content)
    if "Action Input:" in content:
        acts = [m.start() for m in re.finditer(r"Action:", content)]
        send = [a for a in acts if content.startswith("Action: send_message", a)]
        a = send[0] if send else (acts or [0])[-1]
        nxt = [b for b in acts if b > a]
        end = nxt[0] if nxt else len(content)
        start = content.index("Action Input:", a) + len("Action Input:")
        m = re.match(r'\s*"?[^"\s,]+@[^"\s,]+"?\s*,\s*', content[start:end])
        if m:
            start += m.end()
        m = re.match(r'\s*("""|")', content[start:end])
        if m:
            q = m.group(1)
            start += m.end()
            if q == '"""':
                close = content.rfind(q, start, end)
            else:   # a single-quoted body ends at the first quote followed by a line break or the end
                mm = re.search(r'"(?=\s*(\n|$))', content[start:end])
                close = start + mm.start() if mm else -1
            if close != -1:
                end = close
    elif content.lstrip().startswith("MESSAGE:"):
        start = content.index("MESSAGE:") + len("MESSAGE:")
    while start < end and content[start].isspace():
        start += 1
    while end > start and content[end - 1].isspace():
        end -= 1
    return start, end


def span_text(content):
    s, e = reply_span(content)
    return content[s:e]


def short_reply(content):
    return len(span_text(content).split()) <= SHORT_WORDS


SELF_CORRECTS = r"misspoke|I just checked|my apologies|I apologi[sz]e|correction:|let me correct|I was wrong"
