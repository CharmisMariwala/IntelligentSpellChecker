# Member 2 – NLP Spell Checker Module

## Files
- `nlp_spellchecker.py`: NLP engine; place beside Member 1's `app.py`.
- `requirements-member2.txt`: dependencies for this module.
- `integration_example.py`: sample Flask integration and direct usage.
- `test_spellchecker.py`: small smoke-test script.

## Install
From the existing project directory:

```bash
python -m pip install -r requirements-member2.txt
```

## Direct use
```python
from nlp_spellchecker import correct_text, analyze_text

print(correct_text("I recieved teh mesage."))
details = analyze_text("I recieved teh mesage.")
print(details["issues"])
```

`correct_text(text)` returns a string. In Member 1's `app.py`, replace the
commented `from spellchecker import correct_text` line with
`from nlp_spellchecker import correct_text` (or import `analyze_text` for details).

`analyze_text(text)` returns a JSON-serializable dictionary:
- `original`
- `corrected`
- `issues` (each issue includes error type, candidate list, component scores,
  confidence, recommendation and decision)
- `has_errors`
- `confidence_threshold`

## Suggested Flask endpoint integration
In Member 1's `app.py`, add:

```python
from nlp_spellchecker import analyze_text

@app.route("/check", methods=["POST"])
def check():
    user_text = request.json.get("text", "")
    result = analyze_text(user_text)
    print("Original:", result["original"])
    print("Corrected:", result["corrected"])
    return jsonify(result)
```

If the frontend currently expects only `original`, preserve that key; the
additional keys can be consumed by the frontend when Member 1 updates it.
Do not keep both the old and new `/check` route definitions.

## Add domain vocabulary
```python
from nlp_spellchecker import configure_spellchecker
configure_spellchecker(
    domain_terms={"Kubernetes", "FastAPI", "OpenTelemetry"},
    confidence_threshold=0.58
)
```
The built-in protected vocabulary is a starter list. Add terms from the
assignment's labelled data and the team's application domain.

## Scoring method
For each candidate, the module calculates a normalized score:

`0.40 * lexical_similarity + 0.20 * phonetic_similarity +`
`0.15 * frequency_score + 0.25 * context_score`

- Lexical similarity: `difflib.SequenceMatcher`.
- Phonetic similarity: custom Soundex-style code.
- Frequency: `wordfreq` Zipf frequency normalized to 0–1.
- Context: adjacent word-pair frequency proxy from `wordfreq`.

The default correction threshold is 0.58. This is a decision threshold,
not a calibrated probability. Member 3 should test multiple thresholds
against the held-out evaluation dataset.

## Important limitations (document honestly)
- Real-word detection is a conservative set of explicit rules for common
  confusions, not general semantic understanding.
- Context scoring uses adjacent phrase frequency, not a transformer model.
- Capitalized words in the middle of a sentence are protected as likely
  proper nouns; this can miss genuine errors in names or sentence casing.
- Vocabulary coverage depends on the installed wordfreq frequency list (top 50,000 English entries) plus the custom protected terms.
- The scoring weights and threshold are initial engineering choices and
  should be tuned only on a development split, not the final evaluation set.

## Run smoke tests
```bash
python test_spellchecker.py
```
