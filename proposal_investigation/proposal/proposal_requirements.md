# CS230 Project Proposal: Requirements (Autumn 2026)

Collected 2026-10-06 from Ed and the course website. Read-only.

## Sources
| Source | Date | Notes |
|---|---|---|
| Ed #174 "Project Proposal" (pinned, staff: Hengyuan Hu): https://edstem.org/us/courses/106808/discussion/8359485 | posted 2026-10-06 | **Source of truth** per the post itself |
| Ed #1 "Welcome to CS230" (pinned, John Cho): https://edstem.org/us/courses/106808/discussion/8292974 | ~2026-09-22 | Grade weights, late days |
| Ed #146 (website up to date?): https://edstem.org/us/courses/106808/discussion/8349339 | 2026-10-04 | Staff: website not yet updated; follow the syllabus |
| Ed #151 (mandatory project OH?): https://edstem.org/us/courses/106808/discussion/8351229 | 2026-10-04 | TA meetings optional this quarter |
| Ed #158 (project mentor spreadsheet): https://edstem.org/us/courses/106808/discussion/8354827 | 2026-10-05 | Staff: will be posted "tomorrow" |
| Ed #60 (team / external mentor): https://edstem.org/us/courses/106808/discussion/8312598 | ~2026-09-22 | Author rules |
| Ed #74 (building on lab research): https://edstem.org/us/courses/106808/discussion/8319234 | ~2026-09-29 | Ongoing research is OK |
| Course site: https://cs230.stanford.edu/project/ | last year's version | **Outdated** (says Oct 14, 8:30 AM) |

## Due date
- **Tue Oct 13, 2026, 11:59 PM PT** (Ed #174; updated from 8:30 AM). Ignore the website's Oct 14 date.
- Late days: proposal may use up to 3 (out of 6 for the quarter). A group can use a late day only if **every** member has one left.

## Submission (two deliverables)
1. PDF on **Gradescope** (reached through Canvas). Submit once per group, tag all teammates, and tag the pages; mis-tagging may be penalized.
2. **Project topic Google Form**, once per team: https://forms.gle/pVeqLHeBuEkAB7e67. It asks for the title, members and research area(s), and is used for TA matching.

## Length / format
- PDF with title, **project category** (below the title), full names and **SUNet IDs** of all members.
- **300–500 word** description; **≤2 pages excluding references**.
- Categories: Computer Vision, NLP, Generative Modeling, Speech Recognition, Reinforcement Learning, Others (specify).

## Required content (Ed #174)
| Section | What it asks |
|---|---|
| Problem / motivation | The problem being investigated and why it's interesting |
| Challenges | What makes the project hard |
| Dataset | The dataset and how it will be collected |
| Preprocessing (optional) | How the data will be preprocessed; omit if not relevant |
| Method | The proposed method or algorithm; whether existing implementations are used and how they'll be improved or modified |
| Related reading | Background reading and papers |
| Evaluation | Expected qualitative results (plots, figures) and quantitative analysis (metrics, statistical tests) |
| Optional extras | One link to a relevant dataset and one example of prior work |

## Rubric
- Worth **2% of the course grade** (project total 45%: proposal 2, milestone 7, final report 30, poster 6).
- Lenient: following the instructions with a "reasonable plan" should score well. The point is to pick a topic and get early TA feedback.
- Ed's topic rules also shape later grading:
  - **Not novel on its own:** only fine-tuning a pretrained model on a new dataset, only tuning hyperparameters, or only reproducing a paper. These are acceptable as **baselines**.
  - **Novel:**
    - **Application:** full "Novelty" credit, but "Methods" credit needs more than trivial transfer learning.
    - **Algorithm/method:** new architecture, loss, pre-training task, post-processing, etc.
    - **Theory.**
  - **LLM rule:** just prompting LLMs, with no training, does not qualify. The project needs substantive DL training.
  - **Negative results are OK** if analysed in depth (failure cases, lessons learned, alternatives). Staff reply on #174.
- Final project criteria (website): technical quality, significance, novelty.

## Template
- Ed attachment `proposal_template.zip`: https://static.us.edusercontent.com/files/b2LLm4APgEuG7PJU8mVcEqRx. **Not opened.** It's a download and needs the user's OK; probably LaTeX. Section structure not recorded.
- Example of a good proposal (from Ed): https://cs230.stanford.edu/winter2020/example_project_proposal.pdf
- Section 1 slides (recommended): https://drive.google.com/file/d/1dYpcf-je9flOtwAdA8TZJ9VgemH8GjMW/view
- Past projects: http://cs230.stanford.edu/past-projects/

## Teams
- 1–3 people, formed by students. Expected scope scales with team size.
- No separate team-registration deadline (#60).
- An external collaborator should be listed as an author only if they'd count as an author on a normal paper. In that case, state your own contributions clearly.
- Joint projects with another class need approval from both instructors. Discuss at project OH.
- The project can build on ongoing lab research (#74). Define a CS230-specific scope and meet every CS230 deadline. Private (PII) data doesn't need to be shared, but the report must describe it fully.

## TA / mentor matching
- TAs match you to a mentor based on the topic form. The match is a recommendation; you can talk to any TA.
- Project TAs whose areas are relevant here:
  - **Yash Kankariya:** NLP, post-training, AI safety.
  - **Isha Sinha:** NLP, interpretability.
  - Bassem Akoush: LLM, evaluation.
  - Others listed: Hu, Jia, Lum, Shu, Ye.
- Each TA's Calendly link is in #174 and on the Canvas calendar.
- TA meetings are **optional** this quarter (#151). The website's "meet a TA before the deadline" is outdated.

## Notes
- No prompt-injection or agent-directed text seen on any page.
