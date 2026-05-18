#!/usr/bin/env python3
"""
Setup script to download NLTK WordNet corpus.

Run this once to enable semantic similarity matching with WordNet.
This is optional but highly recommended for better semantic matching.
"""

import sys

try:
    import nltk
    print("Downloading NLTK WordNet corpus...")
    nltk.download('wordnet')
    nltk.download('omw-1.4')  # Open Multilingual Wordnet (optional, for multilingual support)
    print("✓ WordNet corpus downloaded successfully!")
    print("Your LCS engine will now use WordNet for improved semantic matching.")
except ImportError:
    print("Error: NLTK not installed. Please run: pip install -r requirements.txt")
    sys.exit(1)
except Exception as e:
    print(f"Error downloading WordNet: {e}")
    sys.exit(1)
