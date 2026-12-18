"""Smoke tests for the Member 2 spell-checker module."""
from nlp_spellchecker import IntelligentSpellChecker

def main():
    checker = IntelligentSpellChecker(confidence_threshold=0.58)

    samples = [
        "I recieved teh mesage.",
        "Your welcome to the meeting.",
        "The API response was recieved by the client.",
        "OpenAI and Python are used in NLP projects.",
    ]
    for sample in samples:
        result = checker.analyze_text(sample)
        print("\nINPUT:    ", result["original"])
        print("OUTPUT:   ", result["corrected"])
        for issue in result["issues"]:
            print("ISSUE:    ", issue["token"], issue["error_type"])
            print("SUGGEST:  ", issue["candidates"][:3])
            print("DECISION: ", issue["decision"])

if __name__ == "__main__":
    main()
