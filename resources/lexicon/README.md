# Turkish Root Lexicon Resources

- **`zemberek-master-dictionary.dict`**: Open-source Turkish common root dictionary from [ahmetaa/zemberek-nlp](https://github.com/ahmetaa/zemberek-nlp) (`morphology/src/main/resources/tr/master-dictionary.dict`), licensed under the **Apache License 2.0**.
- **`zemberek-person-names.dict`**: Open-source Turkish person-names dictionary from [ahmetaa/zemberek-nlp](https://github.com/ahmetaa/zemberek-nlp) (`morphology/src/main/resources/tr/person-names.dict`), licensed under the **Apache License 2.0** (4,382 entries with stem length ≥ 3, registered as `POS="PROPER"`).
- Contains ~28,900 Turkish common root entries plus curated Turkish person-name entries with Part-of-Speech (`P:`) and phonological exception annotations (`A:LastVowelDrop`, `A:Voicing`, `A:NoVoicing`, `A:Doubling`, `A:InverseHarmony`).
- Loaded offline by `poi_classifier.domain.turkish_morphosyntax.load_turkish_root_dictionary()` and `load_turkish_proper_dictionaries()` into Layer 0 (`RootLexicon`).
