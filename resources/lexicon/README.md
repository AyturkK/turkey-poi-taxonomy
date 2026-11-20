# Turkish Root Lexicon Resources

- **`zemberek-master-dictionary.dict`**: Open-source Turkish root dictionary from [ahmetaa/zemberek-nlp](https://github.com/ahmetaa/zemberek-nlp) (`morphology/src/main/resources/tr/master-dictionary.dict`), licensed under the **Apache License 2.0**.
- Contains ~28,900 Turkish root entries with Part-of-Speech (`P:`) and phonological exception annotations (`A:LastVowelDrop`, `A:Voicing`, `A:NoVoicing`, `A:Doubling`, `A:InverseHarmony`).
- Loaded offline by `poi_classifier.domain.turkish_morphosyntax.load_turkish_root_dictionary()` into Layer 0 (`RootLexicon`).
