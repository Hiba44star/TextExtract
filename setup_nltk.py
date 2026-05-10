"""
MediExtract — Setup Script
Run this ONCE before launching the app to download required data.
    python setup_nltk.py
"""

def download_nltk():
    try:
        import nltk
        packages = [
            "punkt",
            "punkt_tab",
            "averaged_perceptron_tagger",
            "averaged_perceptron_tagger_eng",
            "maxent_ne_chunker",
            "maxent_ne_chunker_tab",
            "words",
            "stopwords",
            "treebank",
            "conll2000",
            "brown",
        ]
        for pkg in packages:
            try:
                nltk.download(pkg, quiet=True)
                print(f"  ✓ {pkg}")
            except Exception as e:
                print(f"  ✗ {pkg}: {e}")
        print("\n✅ NLTK data downloaded successfully!\n")
    except ImportError:
        print("⚠️  NLTK not installed. Running with rule-based fallback.\n"
              "    Install with: pip install nltk\n")


def check_spacy():
    try:
        import spacy
        try:
            spacy.load("en_core_web_sm")
            print("✅ spaCy model en_core_web_sm already installed.\n")
        except OSError:
            print("📦 Downloading spaCy model...")
            import subprocess, sys
            subprocess.run([sys.executable, "-m", "spacy", "download", "en_core_web_sm"])
            print("✅ spaCy model installed.\n")
    except ImportError:
        print("⚠️  spaCy not installed. Running with rule-based fallback.\n"
              "    Install with: pip install spacy\n")


if __name__ == "__main__":
    print("=" * 55)
    print("  MediExtract — NLP Suite Setup")
    print("=" * 55)
    print("\n📥 Downloading NLTK datasets...")
    download_nltk()
    print("🧠 Checking spaCy model...")
    check_spacy()
    print("🚀 Setup complete! Run the app with:\n")
    print("    streamlit run app.py\n")
    print("=" * 55)
