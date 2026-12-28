# Video plan (3 minutes or less)

Record the screen with the Gradio demo running on Kaggle (`python app.py`,
public gradio.live link) and the results tables in a second tab. Speak over
it; no slides needed. Times are targets.

| Time | Show | Say (roughly) |
|---|---|---|
| 0:00-0:20 | A paper figure, then a short AI summary of it with one wrong number | "Students read papers through AI summaries now. A wrong number looks exactly like a right one, and these tools rarely show where a number came from." |
| 0:20-0:35 | README diagram | "Pramaan answers questions across 118 papers, shows the figure each answer rests on, says 'not in these papers' when that's true, and checks claims against the paper's own figures. Patram 1.5 does all the reading." |
| 0:35-1:05 | **Ask** tab: an English question, answer, cited figure and page; open "What Patram read" | "Patram read every table and chart once into an evidence card. Search finds the top five figures, Patram looks at each, then answers and cites the figure and the PDF page." |
| 1:05-1:20 | **Ask**: a question no paper answers | "When the papers don't hold the answer, it says so." |
| 1:20-1:35 | **Ask** in Hindi: "संयुक्त प्रशिक्षण से AP कितना बढ़ता है?" (answer: AP rises 2.6 points, Table 7, page 7) | "Ask in Hindi; numbers and terms like BLEU are locked so translation can't change them." |
| 1:35-2:10 | **Check a claim**: paste "As shown in Table 6, AP increases from 21.8 to 24.5 with joint training." (Supported), then the same with 30.5 instead of 21.8 (Refuted) | "Models asked 'is this supported?' tend to say yes. Pramaan never shows Patram the number it's checking: it blanks it, Patram reads the value from the table, and plain code compares." |
| 2:10-2:25 | **Audit a summary**: paragraph with one planted error | "Paste a summary or a reel script: every result sentence is checked; the wrong one is flagged with its figure." |
| 2:25-2:50 | Results table from the README / write-up | "Indexing what Patram read finds the right figure in the top five for 87% of test questions instead of 73%, 91% with Param2; tables go from 63% to 89%. Read-then-judge catches 71% of planted errors instead of 40%, with more false alarms. Re-ranking helped on dev but not significantly on test; we report that." |
| 2:50-3:00 | Known limits list | "Cut-off chart cards and a noisy claim set are the two biggest limits; both are in the write-up. Everything re-runs with one script." |

Tips: zoom the browser to 125%; pre-type the questions; keep the Kaggle
session open before recording (Patram takes about 2 minutes to load).
