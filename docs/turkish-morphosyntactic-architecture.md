# Türkçe Morfosentaktik ve Sözlüksel Çözümleme Mimarisi: Teknik Tasarım Şartnamesi

**Durum:** Uygulamaya Hazır Mimari Şartname (Specification)  
**Hedef Modül:** `src/poi_classifier/domain/turkish_morphosyntax.py`  
**Entegrasyon Noktaları:** `evidence_classifier.py`, `turkish_nlp.py`, `morphological_phrases.py`, `api/experiment_lab.py`, `PipelineLab.tsx`  
**Amaç:** Bu dokümanı okuyan herhangi bir geliştirici veya yapay zekâ ajanı, ek bağlama ihtiyaç duymadan 4 katmanlı modüler Türkçe morfoloji, anlam belirsizliği giderme (WSD), sağ-başlı isim tamlaması çözümleme ve yazım hatası kurtarma motorunu sıfırdan inşa edip `poi_classifier` sistemine entegre edebilmelidir.

---

## 1. Problem Tanımı ve Motivasyon

Mevcut POI sınıflandırma motoru (`KnowledgeGuidedHybridInducer` — `src/poi_classifier/hierarchy/evidence_classifier.py`), Türkçe ek soyma ve sağ-başlı adres koruması içerse de yalnızca anahtar kelime penceresi ve yüzeysel n-gram eşleşmesine dayandığı için dört yapısal dilbilimsel sınırla karşılaşmaktadır:

### 1.1 Sağ-Başlı İsim Tamlamalarında Somut Baş vs. Tamlayan Çatışması
- **Örnek:** `"İş Bankası Müzesi"`
- **Mevcut Sorun:** `_extract_name_signals` içinde `"İş Bankası"` 2 kelimelik eşleşme (`weight=0.92`) aldığı için tek kelimelik `"Müzesi"` (`weight=0.88`) eşleşmesinin önüne geçmekte ve POI hem **`Bankalar > İş Bankası`** hem **`Müzeler`** olarak çift-etiketlenmektedir (hatta banka 1. sıraya çıkmaktadır).
- **Benzer Gerçek Örnekler:**
  - `"Vakıfbank Spor Sarayı Yüzme Havuzu"` → gerçek tür *Spor Tesisleri / Yüzme Havuzu* iken *Vakıfbank* da açılmaktadır.
  - `"DenizBank Universal Aksaray Hastanesi ATM"` → gerçek tür *Bankalar / ATM* iken *Aksaray Hastanesi* nedeniyle *Hastaneler* kökü de açılmaktadır.
  - `"Erzurum Lisesi Konferans Salonu"` → gerçek tür *Toplantı / Konferans Salonu* iken *Liseler* kökü baskın gelmektedir.
- **Kök Neden:** Türkçe **sağ-başlı (right-headed)** bir dildir. `[Tamlayan] + [Tamlanan/Baş + -(s)I]` yapısında sağdaki somut baş (`Müzesi`, `ATM`, `Salonu`, `Yüzme Havuzu`) mekânın türünü (`is-a`) belirler; soldaki kurum ise mekânın yalnızca sahibini/konumunu (tamlayan) bildirir.

### 1.2 Saydam (Taşıyıcı) Başlar ve Hukuki Kabuklar
- **Örnek:** `"CRN Sigorta Aracılık Hizmetleri Limited Şirketi"`
- **Mevcut Sorun:** Eğer *"sadece en sağdaki kelimeye bak, solundakileri yoksay"* gibi saf bir sağ-baş kuralı konursa, bu ifade `"Şirketi"` veya `"Hizmetleri"` olarak etiketlenir ve ayırt edici bilgi (`"Sigorta"`) kaybolur.
- **Doğru Dilbilimsel Davranış:**
  1. `"Limited Şirketi"` bir **Hukuki Kabuktur (`LEGAL_SHELL`)** → sağdan soyulup atılmalıdır.
  2. `"Hizmetleri"` bir **Saydam / Taşıyıcı Baştır (`CONTAINER_HEAD`)** → tek başına ontolojik kategori belirleyemez (*Ne hizmeti?*); solundaki **Alan Tamlayanına (`DOMAIN_MODIFIER`: `"Sigorta"`)** yetki devretmek zorundadır.
  3. Böylece sol taraftaki bilgi tam olarak korunur ve doğru kategori (**`Hizmetler > Finans ve Hukuk > Sigorta Acenteleri`**) seçilir.

### 1.3 Çoklu Morfolojik Ayrıştırma ve Anlam Belirsizliği (Sahte Kök Olmadan)
- **Örnekler:** `"Dondurma"`, `"Dondurmacı"`, `"Dondurmacısı"`, `"Soğuk Hava Dondurma Tesisi"`, `"Savaş Erkek Kuaförü"`, `"Konak Mobilya"`, `"Saray Lokantası"`
- **Mevcut Sorun:** Tek bir yüzeysel biçim birden fazla ek ayrıştırmasına ve anlama gelebilir:
  - `"dondurma"` kelimesi 3 farklı yorum taşıyabilir: *(i)* kalıplaşmış yiyecek adı, *(ii)* `don-dur-ma` (şoklama/dondurma işlemi, isim-fiil), *(iii)* `don-dur-ma` (olumsuz emir fiili).
  - Kelime `"dondurmacısı"` olduğunda, Türkçe morfotaktik kuralı **olumsuzluk ekinden (`-ma`) sonra meslek/uzmanlık yapım eki (`-cı`) gelmesini neredeyse imkânsız kılar** ($P \approx 0.005$).
  - Sağdan sola kör hece/ek kesme yaklaşımları `"sinema" → "sin-e-ma"` veya `"lokanta" → "lokan-ta"` gibi Türkçe'de var olmayan sahte kökler üretir.
- **Doğru Çözüm (Root-First Prefix Trie + Morfotaktik Kafes):** Ayrıştırma **kök sözlüğünden başlayarak soldan sağa** dallanmalıdır. Sözlükte yalnızca kayıtlı kökler (ör. `"don"` ve `"dondurma"`, ama `"sin"` veya `"dondur"` değil) dal açabilir; ardından Katman 2 ek dizilim kurallarıyla olasılıkları hesaplar, Katman 3 bağlama göre anlamı belirginleştirir.

### 1.4 Yazım Hataları ve Yabancı / Ödünç Kelimeler
- **Örnekler:** `"Türkiye İş Bsnkası"`, `"Özkanlar Restorant"`, `"Pink House Cafee"`
- **Mimari İlke:** Katman 1 ve Katman 2 yazım hatası mantığıyla kirletilmemelidir. Sistem önce doğrudan kelime için `process(word)` çağırır; yalnızca geçerli bir kök-ek çözümü üretemediğinde Trie rehberliğinde `word_modified_1, word_modified_2` adaylarını üretip aynı `process(word_modified)` hattına gönderir.

---

## 2. Genel Mimari Genel Bakış (4 Katmanlı Modüler Boru Hattı)

Sistem birbirinden kesin sözleşmelerle ayrılmış **bir sözlük katmanı (Katman 0) ve dört işlem katmanından** oluşur. Her katman tek bir sorumluluğa sahiptir ve alt katmanların ürettiği aday kafesini (lattice) erken eleme yapmadan üst katmana taşır.

```mermaid
flowchart TD
    IN["Girdi POI Adı veya Sözcüğü"] --> K0["Katman 0: RootLexicon ve SenseRegistry"]
    IN --> K4CHECK{"Doğrudan process çalışır mı?"}
    K4CHECK -->|"Evet: word doğrudan işlenir"| K1["Katman 1: RootFirstMorphemeSegmenter"]
    K0 -.->|"Prefix Trie + Bağlı Gövdeler"| K1
    K1 -->|"Aday Dallar: MorphemeSegmentation listesi"| K2["Katman 2: MorphotacticAndSenseScorer"]
    K2 -->|"Olasılıklı Hipotezler: ScoredWordHypothesis"| K4GATE{"Geçerli kök hipotezi >= 0.40 var mı?"}
    K4GATE -->|"Hayır ve len >= 5"| K4["Katman 4: TypoAndLoanwordWrapper"]
    K4 -->|"Trie Damerau-Levenshtein=1 ve Ödünç Haritası: word_modified"| K1
    K4GATE -->|"Evet: Tüm kelimelerin kafesleri hazır"| K3["Katman 3: CompoundNPAndContextResolver"]
    K3 -->|"Kabuk Soyma + Baş/Tamlayan Rolü + Bağlam WSD"| OUT["EvidenceSignal Çıktıları ve Açıklanabilir Karar"]
```

### Katman Sorumluluk Özeti
- **Katman 0 (`RootLexicon & SenseRegistry`):** Modüler kök sözlüğü. Köklerin sözcük türü (`POS`), tamlamadaki sentaktik baş rolü (`HeadRole`), otomatik üretilen ses olayı gövdeleri (`bound_allomorphs`) ve öncül anlam dağılımlarını (`SenseHypothesis`) tutar. Çalışma zamanında `register_root(...)` ile tek satırda yeni kök (ör. `"ğir"`, `pos="VERB"`) eklenebilir. `bootstrap_lexicon_from_ontology(specs)` ile `TURKIYE_ONTOLOGY_SPECS` içeriğini otomatik olarak içeri aktarır.
- **Katman 1 (`RootFirstMorphemeSegmenter` — Saf Yüzey ve Sesbilgisi Katmanı):** `segment_word(word)` fonksiyonu ile kelimeyi soldan sağa Prefix Trie üzerinde tarar; eşleşen her kayıtlı kök önekinde bir dal açar ve kalan kuyruğu yalnızca Türkçe ünlü/ünsüz uyumuna ve yüzey kurallarına göre **%100 kaplayan** tüm **benzersiz** yüzeysel `(kök, [SurfaceSuffix...])` dallarını üretir. Bu katman **işlev-kör ve sözcük-türü-körüdür**: eşsesli ekler (`-ma` olumsuzluk vs isim-fiil) veya eşsesli kökler (`gül` isim vs fiil) burada asla kopyalanmaz. Örnek: `"dondurmacılar"` → yalnızca 2 dal (`don + -dur + -ma + -cı + -lar`, `dondurma + -cı + -lar`); `"yapmamalı"` → yalnızca 2 dal (`yap + -ma + -malı`, `yap + -ma + -ma + -lı`).
- **Katman 2 (`MorphotacticAndSenseScorer` — İşlev Atama ve Morfotaktik Puanlayıcı):** `score_segmentations(...)` / `score_word_lattice(word)` ile Katman 1'den gelen her benzersiz yüzeysel zincirin olası dilbilgisel işlev kombinasyonlarını (`SURFACE_CANONICAL_TO_FUNCTIONS`: ör. `-mA` → `NEGATION` | `VERBAL_NOUN`, `-mAlI` → `NECESSITATIVE`, `-lI` → `WITH_ATTR`) burada açar; kök–ilk ek POS uyumluluğunu (`su[NOUN] + mak ✗` vs `yap[VERB] + mak ✓`), ek–ek geçiş matrisini (`NEGATION -> AGENTIVE ✗`, `NEGATION -> NECESSITATIVE ✓`, `NEGATION -> NEGATION ✗`) ve sözlüksel ekonomi ilkesini ($\exp(-\lambda \cdot N_{\text{deriv}})$) hesaplayarak `AppliedSuffix` etiketli `ScoredWordHypothesis` kafesini döndürür.
- **Katman 3 (`CompoundNPAndContextResolver`):** `analyze_phrase(text)` ile yan yana gelen kelimelerin hipotez kafeslerini alır; sağdan `LEGAL_SHELL` kabuklarını soyar, `ADDRESS_HEAD` / `CONCRETE_HEAD` / `CONTAINER_HEAD` kurallarını uygulayarak sol tamlayanların rolünü ve ağırlık çarpanını (`0.0`, `0.30`, `1.00`, `1.05`) belirler ve bağlamsal kelimelere göre anlam olasılıklarını günceller.
- **Katman 4 (`TypoAndLoanwordWrapper`):** `process_word_with_fallback(word)` hızlı yolda doğrudan Katman 1→2'yi çalıştırır; yalnızca sonuçsuz kalan (`len >= 5`) kelimelerde Trie üzerinden Damerau-Levenshtein mesafesi `1` olan aday kökleri veya ödünç kelime eşlemelerini bularak `word_modified` dizileri üretir, bunları aynı Katman 1→2 hattından geçirir ve `× 0.80` yazım düzeltme cezası uygular.

---

## 3. Veri Yapıları ve Python Sınıf Sözleşmeleri

Yeni modül `src/poi_classifier/domain/turkish_morphosyntax.py` aşağıdaki veri sınıflarını ve tip sözleşmelerini birebir uygulamalıdır. (`EvidenceSignal` doğrudan `poi_classifier.hierarchy.evidence_classifier` veya paylaşılan bir kanıt tipinden alınır; döngüsel importu önlemek için `CandidateSignalSpec` ya da `TYPE_CHECKING` / ortak veri sınıfı kullanılabilir — entegrasyon aşamasında `EvidenceSignal` üretimine dönüştürülür.)

```python
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

POS = Literal["NOUN", "VERB", "ADJ", "PROPER", "UNKNOWN"]

HeadRole = Literal[
    "CONCRETE_HEAD",
    "CONTAINER_HEAD",
    "LEGAL_SHELL",
    "ADDRESS_HEAD",
    "DOMAIN_MODIFIER",
    "PROPER_OR_AMBIGUOUS",
]

SuffixFunction = Literal[
    "CAUSATIVE",
    "NEGATION",
    "VERBAL_NOUN",
    "INFINITIVE",
    "NECESSITATIVE",
    "AGENTIVE",
    "NESS_ABSTRACTION",
    "WITH_ATTR",
    "WITHOUT_ATTR",
    "PLURAL",
    "POSSESSIVE_2SG",
    "POSSESSIVE_3SG",
    "ACCUSATIVE",
    "LOCATIVE",
    "ABLATIVE",
    "DATIVE",
    "GENITIVE",
    "RELATIONAL_KI",
]

PhraseRole = Literal[
    "PRIMARY_CONCRETE_HEAD",
    "TRANSPARENT_CONTAINER_HEAD",
    "GOVERNING_DOMAIN_MODIFIER",
    "SUPPRESSED_POSSESSOR_MODIFIER",
    "PEELED_LEGAL_SHELL",
    "ADDRESS_HEAD",
    "PROPER_MODIFIER",
    "UNRESOLVED",
]


@dataclass(frozen=True)
class SenseHypothesis:
    """Bir kökün tek bir anlamsal hipotezini ve bağlam anahtarlarını tanımlar."""

    sense_id: str
    concept_id: str | None
    label: str
    prior: float
    required_pos: POS = "NOUN"
    context_boost_keywords: tuple[str, ...] = ()


@dataclass(frozen=True)
class RootEntry:
    """Modüler kök sözlüğündeki (Katman 0) tek bir sözlük maddesi."""

    surface: str
    lemma: str
    pos: POS
    head_role: HeadRole
    bound_allomorphs: tuple[str, ...] = ()
    senses: tuple[SenseHypothesis, ...] = ()
    allow_voicing: bool | None = None
    allow_vowel_drop: bool | None = None
    allow_doubling: bool = False
    inverse_harmony: bool = False


@dataclass(frozen=True)
class SurfaceSuffix:
    """Katman 1 yüzeysel ek biçimbirimi (işlev- ve POS-körü, yalnızca sesbilgisi)."""

    surface: str
    canonical: str
    requires_vowel_harmony: bool = True
    harmony_type: Literal["2way", "4way", "none"] = "4way"
    buffer_consonant: str | None = None
    requires_preceding_possessive_surface: bool = False
    is_bound_suffix: bool = False
    subject_to_consonant_assimilation: bool = False


@dataclass(frozen=True)
class SuffixFunctionSpec:
    """Katman 2 ek işlev haritası maddesi (kanonik yüzey -> dilbilgisel görev)."""

    function: SuffixFunction
    attaches_to_pos: frozenset[POS]
    resulting_pos: POS


@dataclass(frozen=True)
class AppliedSuffix:
    """Katman 2 tarafından dilbilgisel işlev atanmış ek adımı."""

    surface: str
    canonical: str
    function: SuffixFunction
    resulting_pos: POS


@dataclass(frozen=True)
class MorphemeSegmentation:
    """Katman 1 çıktısı: Benzersiz yüzeysel kök + ek zinciri (işlev etiketsiz)."""

    surface_word: str
    matched_root_surface: str
    root_entries: tuple[RootEntry, ...]
    suffixes: tuple[SurfaceSuffix, ...]
    is_typo_corrected: bool = False
    original_surface: str | None = None

    @property
    def root_entry(self) -> RootEntry: ...
    def format_chain(self) -> str: ...


@dataclass(frozen=True)
class ScoredWordHypothesis:
    """Katman 2 çıktısı: İşlev atanmış, morfotaktik ve ekonomi ile puanlanmış aday."""

    segmentation: MorphemeSegmentation
    root_entry: RootEntry
    applied_suffixes: tuple[AppliedSuffix, ...]
    morphotactic_prob: float
    economy_prior: float
    sense: SenseHypothesis | None
    combined_word_prob: float
    has_possessive_3sg: bool
    has_agentive: bool
    effective_pos: POS
    effective_head_role: HeadRole

    def format_chain(self, *, include_functions: bool = False) -> str: ...


@dataclass(frozen=True)
class PhraseTokenAnalysis:
    """Katman 3 çıktısı: Tamlama ve bağlam çözümlemesi sonrası sözcük rolü."""

    token_index: int
    raw_token: str
    normalized_token: str
    hypotheses: tuple[ScoredWordHypothesis, ...]
    selected_hypothesis: ScoredWordHypothesis | None
    phrase_role: PhraseRole
    role_weight_multiplier: float
    role_explanation: str


@dataclass(frozen=True)
class TokenSignalAdjustment:
    """EvidenceClassifier kanıt üretimi için token bazlı rol ve ağırlık kararı."""

    token_index: int
    concept_id: str | None
    matched_text: str
    phrase_role: PhraseRole
    base_weight: float
    role_weight_multiplier: float
    adjusted_weight: float
    has_possessive_3sg: bool
    is_typo_corrected: bool
    reason: str


@dataclass(frozen=True)
class PhraseAnalysisResult:
    """Katman 3 nihai çıktısı: Tüm POI adı için morfosentaktik çözümleme."""

    raw_text: str
    tokens: tuple[PhraseTokenAnalysis, ...]
    effective_head_index: int | None
    candidate_signals: tuple[TokenSignalAdjustment, ...] = ()
```

### Temel Sınıf Arayüzleri (Public API)

```python
class RootLexicon:
    def register_root(self, entry: RootEntry) -> None: ...
    def match_prefixes(self, word: str) -> list[tuple[RootEntry, str, bool]]:
        """(root_entry, matched_prefix, used_bound_allomorph) listesi döner."""
    def all_root_surfaces(self) -> tuple[str, ...]: ...


class RootFirstMorphemeSegmenter:
    def __init__(
        self,
        lexicon: RootLexicon,
        suffix_inventory: tuple[SurfaceSuffix, ...] = DEFAULT_SURFACE_SUFFIX_INVENTORY,
        max_suffixes: int = 5,
    ) -> None: ...

    def segment_word(self, word: str) -> list[MorphemeSegmentation]: ...


class MorphotacticAndSenseScorer:
    def __init__(
        self,
        economy_lambda: float = 0.35,
        function_map: Mapping[str, tuple[SuffixFunctionSpec, ...]] = SURFACE_CANONICAL_TO_FUNCTIONS,
    ) -> None: ...

    def score_segmentations(
        self,
        segmentations: list[MorphemeSegmentation],
    ) -> list[ScoredWordHypothesis]: ...

    def score_word_lattice(
        self,
        word: str,
        segmenter: RootFirstMorphemeSegmenter,
    ) -> list[ScoredWordHypothesis]: ...


class CompoundNPAndContextResolver:
    def __init__(
        self,
        lexicon: RootLexicon,
        wrapper: TypoAndLoanwordWrapper,
        ontology_root_by_id: dict[str, str],
        ontology_ancestors_by_id: dict[str, frozenset[str]],
    ) -> None: ...

    def analyze_phrase(self, text: str) -> PhraseAnalysisResult: ...


class TypoAndLoanwordWrapper:
    def __init__(
        self,
        lexicon: RootLexicon,
        segmenter: RootFirstMorphemeSegmenter,
        scorer: MorphotacticAndSenseScorer,
        typo_penalty: float = 0.80,
    ) -> None: ...

    def process_word_with_fallback(self, word: str) -> list[ScoredWordHypothesis]: ...
```

---

## 4. Katman 0 & Katman 1 — Modüler Kök Ağacı, Ses Olayları ve Ek Tablosu

### 4.1 Otomatik Ünsüz Yumuşaması ve Ünlü Düşmesi (`_generate_bound_allomorphs`)

Kullanıcı veya ontoloji yükleyicisi `register_root` ile bir kök kaydettiğinde (ör. `"kebap"`, `"sokak"`, `"şehir"`), sistem ek kod istemeden Türkçe ses olaylarına göre **bağlı gövde allomorflarını (`bound_allomorphs`)** otomatik üretir:

1. **Ünsüz Yumuşaması (Consonant Lenition — çok heceli sözcüklerde veya bilinen tek hecelilerde):**
   - Kök `p` ile bitiyorsa → `b` (`kebap → kebab-`, `kitap → kitab-`, `kasap → kasab-`)
   - Kök `ç` ile bitiyorsa → `c` (`ilaç → ilac-`, `ağaç → ağac-`, `kokoreç → kokorec-`)
   - Kök `t` ile bitiyorsa (sözcük yumuşama istisnası olmayanlarda veya sözlük listesinde) → `d` (`yurt → yurd-`, `kanat → kanad-`, `mescit → mescid-`)
   - Kök `nk` ile bitiyorsa → `ng` (`renk → reng-`)
   - Kök ünlü + `k` ile bitiyorsa (en az 2 heceli ise) → `ğ` (`sokak → sokağ-`, `durak → durağ-`, `konak → konağ-`, `meslek → mesleğ-`, `emlak → emlağ-`, `dernek → derneğ-`, `sağlık → sağlığ-`, `muhtarlık → muhtarlığ-`, `müdürlük → müdürlüğ-`, `etlik → etliğ-`)
   - *(Not: Tek heceli sert `p/ç/t/k` sonlu yabancı/alınma kelimelerde ör. `park`, `market`, `bank` yumuşama olmaz: `park → *parğı` üretilmez. Kural: `vowel_count(lemma) >= 2` veya açık tek heceli yumuşama kümesi `{ "yurt", "tat", "kap", "dip", "uç" }`.)*

2. **Algoritmik Ünlü Düşmesi ve Yönlü Ses Düşmesi (`_generate_bound_allomorphs`):**
   - Sabit 10 kelimelik bir liste yerine **üretken iki genel ses kuralı** uygulanır:
     - **Orta/Son Hece Dar Ünlü Düşmesi (High-Vowel Syncope):** `len >= 4`, en az 2 ünlülü, sertleşme/yumuşama istisnası olmayan ve `-lIk` yapım ekiyle bitmeyen `C + V_dar + C` (`V_dar ∈ {ı, i, u, ü}`) kökleri otomatik olarak `norm[:-2] + norm[-1]` ön-ünlülü bağlı gövdesini üretir (eğer düşen gövdenin son ünsüzü `p/ç/t` ise yumuşamış biçimi de eklenir: `kayıp → kayb`, `kutup → kutb`, `şehir → şehr`, `burun → burn`, `ağız → ağz`, `karın → karn`, `akıl → akl`, `fikir → fikr`, `ömür → ömr`, `göğüs → göğs`, `nesil → nesl`, `hüküm → hükm`).
     - **Yön / Gösterme Adlarında Bulunma/Çıkma Öncesi Ünlü Düşmesi (`pre_loc_abl`):** `içeri, dışarı, ileri, yukarı, bura, şura, ora` kökleri yalnızca `-DA` / `-DAn` ekleri öncesinde geçerli olan kısalmış gövdelerini (`içer-de`, `dışar-dan`, `bur-da`) üretir; `içer-i` veya `içer-si` gibi sahte ayrıştırmalar kesinlikle açılmaz. Böylece hem ölçünlü `"içeride"` hem günlük kullanımdaki `"içerde"` Katman 1'de kayıpsız yakalanır; yazım kuralı tercihi üst katmanlara bırakılır.

3. **Kritik Bağlı Gövde Kısıtı (Bound Allomorph Constraint):**
   - Bağlı gövdeler (`kebab`, `sokağ`, `şehr`, `kayb`, `içer`) **tek başına kelime sonunda kalamaz**.
   - **Ön-ünlülü (`prevocalic`) bağlı gövdeler** (`kebab`, `sokağ`, `şehr`): İlk ek ünlü ile başlamıyorsa (`*kebab-cı`, `*şehr-de`) **reddedilir**; yalnızca `-i/-e/-in` vb. ünlüyle başlayan eklerle birleşir (`şehr + -in + -de`, `şehr + -i + -nde`, `kebab + -ı`, `sokağ + -ı`).
   - **Yön düşmeli (`pre_loc_abl`) bağlı gövdeler** (`içer`, `dışar`, `bur`): Yalnızca `-DA` ve `-DAn` kanonik ekleri öncesinde kabul edilir (`içeri + -de` ← `"içerde"`).

4. **Kısaltma Koruması (`_ABBREVIATION_LEMMAS`):**
   - `atm`, `ptt`, `ltd`, `şti`, `cad`, `sk`, `mah`, `apt` vb. kısaltmalar yalnızca tekil kelime olarak (`tail == ""`) eşleşir; böylece `"atmamalı"` kelimesinin başı yanlışlıkla `"atm"` kısaltmasına bölünmez.

### 4.2 Türkçe Ünlü ve Ünsüz Uyumu Denetleyicisi

Ek zincirinde bir sonraki ek (`sfx`) mevcut gövdeye (`stem`) bağlanırken şu iki ses kuralı zorunlu tutulur:

1. **Ünlü Uyumu (Vowel Harmony):**
   - `BACK_VOWELS = {"a", "ı", "o", "u"}` (kalın), `FRONT_VOWELS = {"e", "i", "ö", "ü"}` (ince).
   - `ROUNDED_VOWELS = {"o", "ö", "u", "ü"}` (yuvarlak), `UNROUNDED_VOWELS = {"a", "e", "ı", "i"}` (düz).
   - Mevcut gövdenin **son ünlüsü** (`last_vowel(stem)`) ve ekin **ilk ünlüsü** (`first_vowel(sfx.surface)`) çıkarılır (ünlü düşmüşse veya hiç ünlü yoksa kural atlanır).
   - **Büyük Ünlü Uyumu (Kalınlık–İncelik):**
     - `requires_vowel_harmony=True` olan eklerde (örn. `-ki`, `-yor` istisna iken diğer eklerin tamamında zorunludur):
       - `last_vowel in BACK_VOWELS` ise `first_vowel in BACK_VOWELS` olmalı;
       - `last_vowel in FRONT_VOWELS` ise `first_vowel in FRONT_VOWELS` olmalı.
   - **Küçük Ünlü Uyumu (Düzlük–Yuvarlaklık / 4-way & 2-way Harmony):**
     - **2-yönlü (`a/e`) ekler** (`-lar/-ler`, `-ma/-me`, `-mak/-mek`, `-da/-de`, `-dan/-den`, `-a/-e`): Daima `a` (kalın sonrası) veya `e` (ince sonrası) uyar.
     - **4-yönlü dar ünlü (`ı/i/u/ü`) ekleri** (`-cı/-ci/-cu/-cü`, `-lık/-lik/-luk/-lük`, `-lı/-li/-lu/-lü`, `-dır/-dir/-dur/-dür`, `-(s)ı/-(s)i/-(s)u/-(s)ü`, `-(n)ın/-(n)in/-(n)un/-(n)ün`):
       - `a, ı` sonrası → `ı`
       - `e, i` sonrası → `i`
       - `o, u` sonrası → `u`
       - `ö, ü` sonrası → `ü`
   - *Önemli Pratik Not:* AnythingPOI verisinde ASCII-katlamalı yazımlar (`"Dondurmacisi"`, `"Kuaforu"`) veya küçük uyum bozulmaları (`"bankasi"` yerine `"bankası"`) bulunabileceği için, segmenter iki modlu çalışabilir: tam Türkçe metinde sıkı uyum (`strict_harmony=True`), saf ASCII girişte (`is_pure_ascii(word)`) yalnızca 4-yönlü katlama uyumu serbest bırakılır; böylece `"Kuaforu"` veya `"Bankasi"` kırılmaz.

2. **Ünsüz Benzeşmesi ve Kaynaştırma (Consonant Assimilation & Buffer Letters):**
   - `VOICELESS = {"f", "s", "t", "k", "ç", "ş", "h", "p"}` ("Fıstıkçı Şahap").
   - Başlangıç ünsüzü `c/ç` veya `d/t` olan eklerde (`-cı/-çı`, `-dur/-tur`, `-da/-ta`, `-dan/-tan`):
     - `stem[-1] in VOICELESS` ise ekin ilk harfi sert (`ç`, `t`) olmalıdır (`kebap` + `-çı`, `market` + `-te`).
     - `stem[-1] not in VOICELESS` ise ekin ilk harfi yumuşak (`c`, `d`) olmalıdır (`dondurma` + `-cı`, `don` + `-dur`).
   - İyelik 3. tekil (`POSSESSIVE_3SG`) kaynaştırma harfi `s` ve İlgi (`GENITIVE`) kaynaştırma harfi `n`:
     - `stem[-1]` ünlü ise `-sı/-si/-su/-sü` ve `-nın/-nin/-nun/-nün` gelir (`dondurma + sı`, `hasan` ünlü değil `n`'li `hasan + ın`, `ali + nin`).
     - `stem[-1]` ünsüz ise kaynaştırmasız `-ı/-i/-u/-ü` ve `-ın/-in/-un/-ün` gelir (`otel + i`, `kebap -> kebab + ı`).
   - İsimlerde zamir `n`'si (pronominal `-n-`): 3. tekil iyelik ekinden sonra hal eki (`LOCATIVE`, `ABLATIVE`, `DATIVE`) geliyorsa araya `n` girer (`kebap + ı + n + da → kebabında`, `caddesi + n + de`). Katman 1 işlev-kör kaldığı için `-nda/-nde/-ndan/-nden/-na/-ne` yüzey ekleri yalnızca bir önceki yüzeyin `{"ı", "i", "u", "ü", "sı", "si", "su", "sü"}` kümesinde olmasını (`requires_preceding_possessive_surface=True`) denetler; önceki ekin dilbilgisel olarak gerçekten `POSSESSIVE_3SG` olduğu ise Katman 2'de doğrulanır.

### 4.3 Kapsamlı Türkçe Ek Envanteri Tablosu

| İşlev (`SuffixFunction`) | Kanonik | Yüzeysel Biçimbirimler (`surface`) | Bağlandığı POS (`attaches_to_pos`) | Sonuç POS (`resulting_pos`) | Ses / Yapı Notu |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `CAUSATIVE` | `-DIr` | `dır, dir, dur, dür, tır, tir, tur, tür` | `{VERB}` | `VERB` | Sert ünsüz benzeşmesi + 4-yönlü uyum (`don + dur`) |
| `CAUSATIVE` | `-t` | `t` | `{VERB}` | `VERB` | Ünlü veya `l/r` bitimli çok heceli fiil (`yap + t` değil, `pişir + t` / `soğut`) |
| `NEGATION` | `-mA` | `ma, me` | `{VERB}` | `VERB` | Katman 1'de tek `-mA` yüzeyi; işlev ayrımı Katman 2'de (`dondur + ma`) |
| `VERBAL_NOUN` | `-mA` | `ma, me` | `{VERB}` | `NOUN` | Katman 1'de tek `-mA` yüzeyi; Katman 2'de `NOUN` sonucu verir |
| `NECESSITATIVE` | `-mAlI` | `malı, meli` | `{VERB}` | `VERB` | 2-yönlü uyum, kip/çekim eki (`yap + ma + malı`) |
| `VERBAL_NOUN` | `-Iş` | `ış, iş, uş, üş, yış, yiş, yuş, yüş` | `{VERB}` | `NOUN` | Ünlü sonrası `y` kaynaştırmalı (`giriş`, `çıkış`) |
| `INFINITIVE` | `-mAk` | `mak, mek` | `{VERB}` | `NOUN` | 2-yönlü uyum (`yap + mak`, `ğir + mek`) |
| `AGENTIVE` | `-CI` | `cı, ci, cu, cü, çı, çi, çu, çü` | `{NOUN}` | `NOUN` | Benzeşme + 4-yönlü uyum (`dondurma + cı`, `kebap + çı`) |
| `NESS_ABSTRACTION` | `-lIk` | `lık, lik, luk, lük` | `{NOUN, ADJ}` | `NOUN` | 4-yönlü uyum (`sağlık`, `muhtarlık`) |
| `NESS_ABSTRACTION` | `-lIğ` | `lığ, liğ, luğ, lüğ` | `{NOUN, ADJ}` | `NOUN` | Bağlı allomorf; ardından ünlüyle başlayan ek şart (`muhtarlığ + ı`) |
| `WITH_ATTR` | `-lI` | `lı, li, lu, lü` | `{NOUN}` | `ADJ` | 4-yönlü uyum (`hamsi + li`, `kaşar + lı`) |
| `WITHOUT_ATTR` | `-sIz` | `sız, siz, suz, süz` | `{NOUN}` | `ADJ` | 4-yönlü uyum |
| `PLURAL` | `-lAr` | `lar, ler` | `{NOUN}` | `NOUN` | 2-yönlü uyum (`restoran + lar`, `lise + ler`, `*kelebek + lar ✗`) |
| `POSSESSIVE_3SG` | `-sI` | `sı, si, su, sü` (ünlü sonu) | `{NOUN, ADJ}` | `NOUN` | Ünlü sonrası `s` kaynaştırmalı tamlanan (`müze + si`, `araba + sı`) |
| `POSSESSIVE_3SG` / `ACCUSATIVE` | `-I` | `ı, i, u, ü` (ünsüz sonu) | `{NOUN, ADJ}` | `NOUN` | Katman 1'de tek `-I` yüzeyi; Katman 2'de İyelik 3. tekil (`0.75`) veya Belirtme (`0.25`) |
| `ACCUSATIVE` | `-yI` · `-nI` | `yı, yi, yu, yü` · `nı, ni, nu, nü` | `{NOUN}` | `NOUN` | Ünlü sonrası `y` (`araba + yı`); 3. tekil iyelik sonrası zamir `n`'si (`araba + sı + nı`) |
| `POSSESSIVE_2SG` / `GENITIVE` | `-(I)n` | `ın, in, un, ün` (ünsüz sonu) | `{NOUN, ADJ}` | `NOUN` | Katman 1'de tek `-(I)n` yüzeyi; Katman 2'de `POSSESSIVE_2SG` (`şehr + in + de`) veya `GENITIVE` |
| `GENITIVE` | `-nIn` | `nın, nin, nun, nün` (ünlü sonu) | `{NOUN, PROPER}` | `NOUN` | Ünlü sonrası `n` kaynaştırmalı tamlayan (`ali + nin`, `araba + sı + nın`) |
| `LOCATIVE` | `-DA` | `da, de, ta, te` · `nda, nde` (iyelik sonrası) | `{NOUN}` | `NOUN` | Benzeşme + 2-yönlü uyum |
| `ABLATIVE` | `-DAn` | `dan, den, tan, ten` · `ndan, nden` (iyelik sonrası) | `{NOUN}` | `NOUN` | Benzeşme + 2-yönlü uyum |
| `DATIVE` | `-(y)A` | `ya, ye` (ünlü sonu) · `a, e` (ünsüz sonu) · `na, ne` (iyelik sonrası) | `{NOUN}` | `NOUN` | Ünlü + `y` kaynaştırma |
| `RELATIONAL_KI` | `-ki` | `ki` | `{NOUN}` | `ADJ` | İstisna: ünlü uyumu aramaz (`evde + ki`) |

### 4.4 Soldan-Sağa DFS Ek Zinciri Kaplama Algoritması (`_cover_tail_with_suffixes`)

Katman 1 şu algoritmayı izler:

```python
def segment_word(self, word: str) -> list[MorphemeSegmentation]:
    norm = normalize_turkish(word)  # İ->i, I->ı, â->a, î->i, û->u
    results: list[MorphemeSegmentation] = []

    # Adım A: Prefix Trie üzerinden tüm kayıtlı kök eşleşmelerini bul
    for root_entry, matched_prefix, used_bound in self.lexicon.match_prefixes(norm):
        tail = norm[len(matched_prefix) :]

        # Kural: Bağlı gövde (kebab-, sokağ-, şehr-) tek başına kalamaz
        if used_bound and not tail:
            continue

        if not tail:
            results.append(
                MorphemeSegmentation(
                    surface_word=word,
                    matched_root_surface=matched_prefix,
                    root_entry=root_entry,
                    suffixes=(),
                )
            )
            continue

        # Adım B: Kalan kuyruğu DFS ile bilinen Türkçe ek dizileriyle %100 kapla
        for chain in self._cover_tail_dfs(
            stem=matched_prefix,
            tail=tail,
            used_bound=used_bound,
            depth=0,
        ):
            results.append(
                MorphemeSegmentation(
                    surface_word=word,
                    matched_root_surface=matched_prefix,
                    root_entry=root_entry,
                    suffixes=tuple(chain),
                )
            )

    return results
```

`_cover_tail_dfs` içinde her adımda:
1. `tail == ""` ise `[[]]` döndür (tam kaplama başarıldı).
2. `depth >= max_suffixes` (`5`) ise `[]` döndür (sonsuz ayrıştırmayı önle).
3. Envanterdeki her `sfx` için:
   - `tail.startswith(sfx.surface)` kontrolü yapılır.
   - `depth == 0 and used_bound` ise `sfx.surface[0]` ünlü olmalıdır.
   - `_is_phonologically_compatible(stem, sfx, has_prev_possessive)` kontrolü geçilmelidir (ünlü uyumu, sert ünsüz benzeşmesi, ünlü/ünsüz sonu kaynaştırma `s`/`y`/`n` kuralları).
   - Uyuyorsa `stem + sfx.surface` yeni gövde olur ve `tail[len(sfx.surface):]` üzerinde özyinelemeli çağrı yapılır.

**Neden `"sinema"` → `"sin-e-ma"` Olmaz?**  
`"sin"` sözlükte kök olarak bulunmadığı için `match_prefixes("sinema")` yalnızca tam kayıtlı kök olan `"sinema"`'yı döndürür (`tail = ""`).  
**Neden `"dondurmacısı"` ve `"yapmamalı"` Katman 1'de Tam İki Benzersiz Yüzey Dalı Üretir?**  
Katman 1 tamamen **işlev-kör ve POS-körü** olduğundan eşsesli ekleri (`-ma`: olumsuzluk vs isim-fiil) veya eşsesli kökleri (`gül`: isim vs fiil) asla kopyalamaz; çıktıyı `(kök_lemma, yüzey_ek_dizisi)` anahtarıyla tekilleştirir:
- `"dondurmacısı"` → yalnızca 2 benzersiz yüzey zinciri:
  1. `don + -dur + -ma + -cı + -sı`
  2. `dondurma + -cı + -sı`
- `"yapmamalı"` → yalnızca 2 benzersiz yüzey zinciri:
  1. `yap + -ma + -malı`
  2. `yap + -ma + -ma + -lı` *(Katman 1 `-lı` ekine henüz anlamsal rol atamaz; geçerli bir yüzey eki olduğu için bu dalı üretip Katman 2'ye bırakır.)*

---

## 5. Katman 2 — İşlev Dallandırma, Morfotaktik Geçiş Matrisi ve Ekonomi İlkesi

Katman 2 (`MorphotacticAndSenseScorer`), Katman 1'in ürettiği benzersiz yüzey dallarını alır; önce her `SurfaceSuffix` adımını `SURFACE_CANONICAL_TO_FUNCTIONS` üzerinden olası dilbilgisel işlevlerine (`AppliedSuffix`) ve kökün tüm `RootEntry` (POS) adaylarına açar, ardından **4 matematiksel faktörün çarpımıyla** olasılıklandırır:

### 5.1 Kök–İlk Ek Uyum Katsayısı ($P_{\text{attach}}$)
- Eğer `suffixes` boşsa $P_{\text{attach}} = 1.0$.
- İlk ek `sfx_1 = suffixes[0]` ise:
  $$P_{\text{attach}}(\text{sfx}_1 \mid \text{POS}_{\text{kök}}) = \begin{cases} 1.0, & \text{eğer } \text{POS}_{\text{kök}} \in \text{sfx}_1.\text{attaches\_to\_pos} \\ 0.001, & \text{aksi halde (kural ihlali)} \end{cases}$$
- **Somut Örnek:**
  - `"yap" [VERB] + "-mak" [attaches_to={VERB}]` $\implies P_{\text{attach}} = 1.0$.
  - `"su" [NOUN] + "-mak" [attaches_to={VERB}]` $\implies P_{\text{attach}} = 0.001$ (isim köküne mastar eki gelemez; bu yüzden *"su + mak"* dalı pratikte sıfırlanır ve eğer baharat olan `"sumak"` sözlükteyse tek başına yaşar).

### 5.2 Ek–Ek Morfotaktik Geçiş Matrisi ($P_{\text{trans}}(\text{ek}_{k+1} \mid \text{ek}_k)$)

Türkçe sondan eklemeli yapıda eklerin **sırası ve birbirini takip etme kuralları** kesindir (önce fiilden fiil/isim yapım ekleri, sonra isimden isim yapım ekleri, en sonda çoğul $\to$ iyelik $\to$ hal çekim ekleri). Başlıca geçiş katsayıları:

| Önceki Ek İşlevi | Sonraki Ek İşlevi | Geçiş Olasılığı $P_{\text{trans}}$ | Dilbilimsel Gerekçe |
| :--- | :--- | :---: | :--- |
| `NEGATION` (`-ma`) | `NEGATION` (`-ma`) | **`0.001`** | **Yasak:** Çift olumsuzluk (`*yap-ma-ma-...`) olanaksızdır. |
| `NEGATION` (`-ma`) | `NECESSITATIVE` (`-malı`) | **`0.950`** | Çok üretken olumsuz gereklilik kipi (`yap + ma + malı`). |
| `NEGATION` (`-ma`) | `VERBAL_NOUN` (`-ma`) | **`0.550`** | Olumsuz isim-fiil (`yapmama kararı`, `gelmeme durumu`). |
| `VERBAL_NOUN` (`-ma`) | `WITH_ATTR` (`-lı`) | **`0.150`** | Sözdizimsel olarak mümkün ancak nadir; kip okumasına (`-malı`) kıyasla düşük kalır. |
| `NEGATION` (`-ma`) | `AGENTIVE` (`-cı`), `POSSESSIVE_3SG`, `PLURAL`, `LOCATIVE`, `WITH_ATTR` | **`0.005`** | **Yasak:** Olumsuz fiil gövdesinden doğrudan meslek adı (`*dondurma[olumsuz]+cı`), sıfat veya iyelik türetilemez. |
| `INFINITIVE` (`-mak`) | `AGENTIVE` (`-cı`), `PLURAL` | **`0.010`** | Mastar üstüne `-cı` gelmez (`*yapmakçı`). |
| `PLURAL`, `POSSESSIVE_3SG`, `GENITIVE`, `LOCATIVE`, `ABLATIVE`, `DATIVE` | `CAUSATIVE`, `VERBAL_NOUN`, `NEGATION`, `AGENTIVE`, `NESS_ABSTRACTION` | **`0.005`** | **Yasak:** Çekim ekinden sonra (istisna `-ki` ve nadiren kalıplaşmış `-ler+lik` dışında) yapım eki gelmez. |
| Aynı çekim grubu | Aynı çekim grubu (`PLURAL -> PLURAL`, `POSSESSIVE_3SG -> POSSESSIVE_3SG`) | **`0.001`** | Çift iyelik / çift çoğul olamaz. |
| `POSSESSIVE_3SG` | `GENITIVE`, `LOCATIVE`, `ABLATIVE`, `DATIVE` | **`0.980`** | Standart Türkçe çekim sırası (`caddesi + nde`, `müzesi + ne`). |
| `LOCATIVE`, `ABLATIVE`, `DATIVE` | `POSSESSIVE_3SG`, `PLURAL` | **`0.005`** | Hal eki kelimenin en dış çekim halkasıdır (sonrasında yalnızca `-ki` gelebilir: `0.90`). |
| `CAUSATIVE` (`-dur`) | `VERBAL_NOUN` (`-ma`) | **`0.900`** | Eylem $\to$ işlem adı geçişi (`dondur + ma`). |
| `CAUSATIVE` (`-dur`) | `NEGATION` (`-ma`) | **`0.880`** | Eylem $\to$ olumsuz eylem (`dondur + ma`). |
| `CAUSATIVE` (`-dur`) | `INFINITIVE` (`-mak`) | **`0.950`** | Eylem $\to$ mastar (`dondur + mak`). |
| `VERBAL_NOUN` (`-ma`) | `AGENTIVE` (`-cı`) | **`0.850`** | `-ma` fiili isme çevirdiği için `-cı` alabilir (*dondurma işini yapan*). |
| `VERBAL_NOUN` (`-ma`) | `POSSESSIVE_3SG` (`-sı`) | **`0.920`** | Eylem adı tamlanan olabilir (*gıda dondurması*). |
| `AGENTIVE` (`-cı`) | `PLURAL` (`-lar`), `POSSESSIVE_3SG` (`-sı`), `NESS_ABSTRACTION` (`-lık`) | **`0.980`** | Çok üretken POI ek dizilimi (`dondurma + cı + sı`, `balık + çı + lar`). |
| `PLURAL` (`-lar`) | `POSSESSIVE_3SG` (`-ı`) | **`0.980`** | Çoğul sonrası 3. tekil/çoğul iyelik (`restoran + lar + ı`, `otobüs durak + lar + ı`). |

*(Eğer bir daldaki `VERBAL_NOUN(-ma)` ile `NEGATION(-ma)` aynı yüzeyden geliyorsa, Katman 2 her iki yorum için de `AppliedSuffix` üzerinde ayrı hipotez skorlar: `NEGATION` yorumu `0.005` ile elenirken `VERBAL_NOUN` yorumu `0.850` ile yaşar!)*

### 5.3 Sözlüksel Ekonomi İlkesi (Lexicalization Economy Prior)
Türkçe'de bir sözcük zamanla sözlükselleşmişse (`"dondurma"` artık yerleşik bir isim köküdür), onu yeniden en ilkel fiil kökünden türetmek yerine yerleşik sözcüğü tercih etmek (Pāṇini / Economy Principle) gerekir:

$$P_{\text{econ}} = \exp\bigl(-\lambda \cdot N_{\text{deriv}}\bigr), \quad \lambda = 0.35$$

Burada $N_{\text{deriv}}$, yapım eklerinin (`CAUSATIVE`, `VERBAL_NOUN`, `NEGATION`, `INFINITIVE`, `AGENTIVE`, `NESS_ABSTRACTION`, `WITH_ATTR`, `WITHOUT_ATTR`) sayısıdır; çekim ekleri (`PLURAL`, `POSSESSIVE_3SG`, hal ekleri) cezalandırılmaz.
- `"dondurma + cı + sı"` için $N_{\text{deriv}} = 1 \implies P_{\text{econ}} = e^{-0.35} \approx 0.705$.
- `"don + dur + ma + cı + sı"` için $N_{\text{deriv}} = 3 \implies P_{\text{econ}} = e^{-1.05} \approx 0.350$.

### 5.4 Birleşik Kelime-İçi Hipotez Skoru ve Normalizasyon
Kökün her anlam hipotezi `sense` (`sense.required_pos` değerinin kök POS'uyla uyumlu olması şartıyla; yoksa anlam öncülü × `0.05` düşürülür) için ham skor hesaplanır:

$$S_{\text{raw}}(h) = P_{\text{attach}} \cdot \left(\prod_{k=1}^{m-1} P_{\text{trans}}(\text{ek}_{k+1} \mid \text{ek}_k)\right) \cdot P_{\text{econ}} \cdot P_0(\text{sense} \mid \text{kök})$$

Ardından tüm hipotezlerin skorları toplanarak normalize edilir ($P_{\text{norm}}(h) = S_{\text{raw}}(h) / \sum_{j} S_{\text{raw}}(j)$) ve `combined_word_prob >= 0.02` olan tüm dallar büyükten küçüğe sıralanarak Katman 3'e iletilir.

---

## 6. Katman 3 — Türkçe İsim Tamlaması Çözümleme ve Bağlamsal Anlam Güncelleme

`CompoundNPAndContextResolver.analyze_phrase(text)` tüm kelimelerin Katman 2 (gerekirse Katman 4 üzerinden kurtarılmış) `ScoredWordHypothesis` kafeslerini alır ve **4 aşamalı sağ-sol tamlama çözümlemesi** uygular:

### Adım 1: Sağdan Hukuki / İdari Kabuk Soyma (`Legal & Administrative Shell Peeling`)
- Token dizisinin en sağından sola doğru yürünür.
- Şu token'lar kabuk olarak soyulur (`phrase_role = "PEELED_LEGAL_SHELL"`, `role_weight_multiplier = 0.0`):
  - Sayılar (`1`, `2`, `5114`), adres/bina işaretleri (`no`, `kat`, `blok`),
  - `HeadRole == "LEGAL_SHELL"` olan hukuki unvanlar ve kurumsal kuyruklar: `limited`, `şirketi`, `şirket`, `ltd`, `şti`, `anonim`, `a`, `ş`, `sanayi`, `san`, `ticaret`, `tic`, `holding`, `grup`, `şubesi`, `şube`, `temsilciliği`, `genel müdürlüğü`.
- Kabuklar soyulduktan sonra geriye kalan en sağdaki anlamlı token **`effective_head_idx`** olarak atanır.

### Adım 2: Sağ-Başlı Adres Koruması (`ADDRESS_HEAD`)
- Eğer `tokens[effective_head_idx].effective_head_role == "ADDRESS_HEAD"` (`cadde`, `caddesi`, `sokak`, `sokağı`, `bulvar`, `bulvarı`, `mahalle`, `mahallesi`, `apartman`, `apartmanı`, `site`, `sitesi`) ve `effective_head_idx >= 1` ise:
  - `tokens[effective_head_idx]`: `phrase_role = "ADDRESS_HEAD"`, `role_weight_multiplier = 1.0`.
  - Solundaki tüm token'lar (`0 <= i < effective_head_idx`): `phrase_role = "SUPPRESSED_POSSESSOR_MODIFIER"`, `role_weight_multiplier = 0.0` (adresin özel/hatıra adıdır, mekanın türü değildir; ör. `"Sağlık Ocağı Caddesi"`, `"Hisar Caddesi 2"`, `"Prof. Dr. Atakan Yalçın Caddesi"`).

### Adım 3: Somut Baş (`CONCRETE_HEAD`) vs. Saydam Baş (`CONTAINER_HEAD`) Kuralı

`tokens[effective_head_idx]`'in rolüne göre iki kritik yol ayrılır:

#### Durum 3A — Sağ-Baş Bir Somut Mekan Başı (`CONCRETE_HEAD`) İse
*(Örnek: `Müzesi`, `Camisi`, `İlkokulu`, `Lisesi`, `Üniversitesi`, `Hastanesi`, `Eczanesi`, `Parkı`, `Kalesi`, `Kulesi`, `Taksi`, `Otoparkı`, `Durağı`, `ATM`, `Havuzu`, `Restoranı`, `Lokantası`, `Oteli`, `Kuaförü`.)*
1. `tokens[effective_head_idx]` → `phrase_role = "PRIMARY_CONCRETE_HEAD"`, `role_weight_multiplier = 1.0` (eğer `has_possessive_3sg=True` ise iyelik/tamlanan eki sağ-başı doğruladığı için ek `+0.04` güven bonusu kazanır). *(Bitişik çok-kelimeli somut başlar — ör. `"Yüzme Havuzu"`, `"Halı Saha"`, `"Saat Kulesi"`, `"Besi Çiftliği"` — birlikte tek sağ-baş span'ı oluşturur.)*
2. Solundaki her token (`0 <= i < head_span_start`) için ontoloji ilişkisi denetlenir:
   - **Durum 3A-i (Aynı Daldan Alt-Tür Tamlayanı — KORUNUR!):** Eğer soldaki token'ın işaret ettiği kavram (`left_cid`), sağdaki somut başın kavramının (`head_cid`) **alt düğümü (`head_cid in ontology_ancestors_by_id[left_cid]`)** veya aynı düğümü ise *(ör. `"Balık Restoranı"`, `"Anadolu Lisesi"`, `"Diş Kliniği"`, `"Kadın Kuaförü"`)*:
     - `phrase_role = "GOVERNING_DOMAIN_MODIFIER"`, `role_weight_multiplier = 1.0`. Sistem ağaçta yaprağa iner!
   - **Durum 3A-ii (Farklı Ontoloji Kökünden Tamlayan — BASKILANIR!):** Eğer soldaki token **farklı bir ontoloji köküne (`ontology_root_by_id[left_cid] != ontology_root_by_id[head_cid]`)** veya sağdaki başın kardeş/çelişen dalına işaret ediyorsa *(ör. `"İş Bankası Müzesi"`, `"Aksaray Hastanesi ATM"`, `"Vakıfbank Yüzme Havuzu"`, `"Adliye Taksi"`)*:
     - `phrase_role = "SUPPRESSED_POSSESSOR_MODIFIER"`, `role_weight_multiplier = 0.30`.
     - Bu çarpanla `0.92 * 0.30 = 0.276` değerine düşen sol tamlayan, `min_descent_confidence` (`0.45`) eşiğini geçemediği için **ikinci bir sahte kök açamaz**, ancak kanıt izinde açıklanabilir tamlayan bilgisi olarak görünür.

#### Durum 3B — Sağ-Baş Bir Saydam / Taşıyıcı Baş (`CONTAINER_HEAD`) İse
*(Örnek: `Hizmetleri`, `Merkezi`, `Salonu`, `Tesisleri`, `Kurumu`, `Evi`, `Yeri`, `Ofisi`, `Bürosu`, `Mağazası`, `Dükkânı`, `Atölyesi`, `Kulübü`.)*
1. Saydam baş tek başına yeterli değildir; solundaki `0 <= i < effective_head_idx` aralığında `DOMAIN_MODIFIER` veya `CONCRETE_HEAD` rolünde anlamlı kategori kavramı taranır (`"Sigorta Aracılık"`, `"Ağız ve Diş Sağlığı"`, `"Düğün"`, `"Konferans"`, `"Güzellik"`, `"Spor"`, `"Kültür"`, `"Mali Müşavirlik"`, `"Hamsi"`).
2. Eğer solda böyle en az bir alan tamlayanı bulunduysa:
   - Bulunan alan tamlayanı (`"Sigorta"`) → `phrase_role = "GOVERNING_DOMAIN_MODIFIER"`, **`role_weight_multiplier = 1.05`**.
   - Sağdaki saydam baş (`"Hizmetleri"`, `"Merkezi"`) → `phrase_role = "TRANSPARENT_CONTAINER_HEAD"`: eğer sol tamlayanla aynı köktense `1.00`, aksi halde saydam baş jenerik başka bir dalı çekmesin diye `0.40` alır.
3. Solda hiçbir alan tamlayanı yoksa *(ör. `"Hasan'ın Yeri"`, `"Moda Salonu"`)*:
   - `"Hasan'ın"` bilinmeyen özel ad / `GENITIVE` olduğundan `PROPER_MODIFIER` sayılır; saydam baş (`"Yeri"`) veya deyim öncülleri devrede kalır (`role_weight_multiplier = 1.0`).

### Adım 4: Bağlamsal Anlam Güncellemesi (`Contextual Sense Conditioning`)
Bir kelimenin Katman 2'de birden fazla anlam hipotezi varsa (`len(hypotheses_by_sense) > 1`), yanındaki bağlam kelimeleri (`context_words`) üzerinden skorlar çarpımsal güncellenip yeniden normalize edilir:
1. **Bağlam Çapa Boost'u (`× 2.5`):** Hipotezin `sense.context_boost_keywords` kümesi, aynı cümledeki diğer kelimelerin kök veya ekleriyle kesişiyorsa o anlam hipotezinin olasılığı `× 2.5` artırılır.
   - *Örnek:* `"dondurma"` kelimesinin `SENSE_ICE_CREAM_FOOD` hipotezinin `context_boost_keywords` kümesi `("maraş", "külah", "tatlı", "pastane", "kafe", "waffle", "süt")`; `SENSE_INDUSTRIAL_FREEZING` hipotezinin ise `("soğuk", "hava", "depo", "gıda", "şoklama", "tesis", "lojistik", "sanayi")`.
2. **Ön-Konum Özel İsim Boost'u (`× 2.2`):** Eğer kelime sağ-baş değilse (`token_index < effective_head_idx`) ve sağında güçlü bir `PRIMARY_CONCRETE_HEAD` varsa, kelimenin `PROPER_NAME` anlam hipotezinin olasılığı (ör. `"Savaş Kuaför"`, `"Konak Mobilya"`, `"Moda Parkı"`, `"Deniz Eczanesi"`, `"Yıldız Lokantası"`) `× 2.2` güçlendirilir ve o kelimenin kendi kategori anlamı geri plana düşer.

---

## 7. Katman 4 — Trie-Rehberli Yazım Hatası ve Ödünç Kelime Kurtarma

Katman 4 (`TypoAndLoanwordWrapper.process_word_with_fallback(word)`), dil kurallarına dokunmadan gürültülü girdileri şu kesin iki adımlı algoritma ile çözer:

1. **Hızlı Yol (Fast Path — Kelimelerin ~%98'i):**
   - `direct_hyps = scorer.score_word_lattice(word, segmenter)` çağrılır.
   - Eğer `direct_hyps` boş değilse ve `direct_hyps[0].combined_word_prob >= 0.40` (bilinen kök + geçerli morfotaktik zincir) ise **hiçbir yazım düzeltme araması yapılmadan** doğrudan `direct_hyps` döndürülür.
2. **Yavaş Yol (Slow Path — Yalnızca Çözülemeyen ve `len >= 5` Kelimeler):**
   - **A) Yabancı / Ödünç Kelime Normalizasyon Haritası (`LOANWORD_NORMALIZATION_MAP`):**
     - `{"restorant": "restoran", "restaurant": "restoran", "cafee": "kafe", "coiffeur": "kuaför", "hair": "kuaför", "pharmacy": "eczane", "hospital": "hastane", "university": "üniversite", "museum": "müze", "hotel": "otel", "bakery": "fırın", "butcher": "kasap"}` (ve ASCII eşdeğerleri). Eşleşme varsa `word_modified_1` oluşturulur.
   - **B) Trie / Kök Sözlüğü Üzerinde Damerau–Levenshtein Mesafesi = 1 Aday Üretimi:**
     - Kelimenin olası kök önek uzunlukları $k \in [4, \min(\text{len}(\text{word}), 14)]$ taranarak `prefix = word[:k]`, `tail = word[k:]` ayrılır.
     - Kök sözlüğündeki `len(root.surface) >= 4` olan tüm kökler arasında:
       - Ön filtre (hız için): `abs(len(prefix) - len(root)) <= 1` VE `(prefix[0] == root[0] or prefix[-1] == root[-1])` (bu basit filtre arama uzayını %95 daraltır; örnek `bsnka` ile `banka` ilk ve son harfte `b..a` eşleşir!).
       - Tam Damerau–Levenshtein mesafesi (`edit_distance == 1`: 1 yerine koyma, 1 silme, 1 ekleme veya bitişik 2 harf yer değiştirme; klavye komşusu veya sesli-sessiz sıçramada öncelik `0.05` yüksek).
     - Eşleşen en iyi **en fazla 5** kök için `word_modified = candidate_root + tail` (ör. `"bsnka"` + `"sı"` $\to$ `"bankası"`) üretilir.
   - **C) Aynı Boru Hattının Yeniden Çağrılması (`process(word_modified)`):**
     - Her `word_modified` aynı `scorer.score_word_lattice(word_modified, segmenter)` fonksiyonuna verilir!
     - Yani yazım hatası düzeltildikten sonra Türkçe ek ve morfotaktik kuralları (Katman 1 + Katman 2) eksiksiz işlemeye devam eder.
     - Geçerli dönen hipotezlerin tümü `is_typo_corrected = True`, `original_surface = word` olarak işaretlenir ve skorları `typo_penalty = 0.80` ile çarpılır.

---

## 8. Uçtan Uca Çalışılmış 6 Somut Örnek (Adım Adım İz)

### Örnek 1: `"Dondurmacısı"` vs `"Soğuk Hava Dondurma Tesisi"`
- **Kayıtlı Kökler (Katman 0):**
  - `"don"` (`VERB`, `DOMAIN_MODIFIER`, senses: `SENSE_FREEZE(concept=None, prior=0.70)`, `SENSE_GARMENT(pos="NOUN", prior=0.30)`)
  - `"dondurma"` (`NOUN`, `DOMAIN_MODIFIER`, senses: `SENSE_ICE_CREAM(concept="food.bakery_dessert.patisserie", prior=0.85, boost=("maraş","külah","kafe","tatlı"))`, `SENSE_INDUSTRIAL_FREEZE(concept="services.business.industrial", prior=0.15, boost=("soğuk","hava","depo","tesis","gıda"))`)
  - *(Not: `"dondur"` sözlükte kök olarak KAYITLI DEĞİLDİR.)*

**Durum A — Girdi: `"Dondurmacısı"`**
1. **Katman 1 (`segment_word` — Saf Yüzey):** Soldan sağa kök taraması yalnızca **2 benzersiz yüzey dalı** üretir:
   - Dal 1: `don + -dur + -ma + -cı + -sı`
   - Dal 2: `dondurma + -cı + -sı`
2. **Katman 2 (`score_segmentations` — İşlev Dallandırma ve Puanlama):**
   - Dal 1'deki `-ma` yüzeyi Katman 2'de `NEGATION` (1a) ve `VERBAL_NOUN` (1b) işlevlerine açılır:
     - 1a (`don[VERB] + -dur[CAUSATIVE] + -ma[NEGATION] + -cı[AGENTIVE] + -sı[POSSESSIVE_3SG]`): POS uyuşmazlığı + `NEGATION -> AGENTIVE` (`0.005`) nedeniyle $P \approx 0.0000$ (elendi!).
     - 1b (`don[VERB] + -dur[CAUSATIVE] + -ma[VERBAL_NOUN] + -cı[AGENTIVE] + -sı[POSSESSIVE_3SG]`): $P_{\text{trans}} = 0.7497$, $P_{\text{econ}} = 0.3499 \implies P \approx 21.0\%$.
   - Dal 2 (`dondurma[NOUN] + -cı[AGENTIVE] + -sı[POSSESSIVE_3SG]`): `SENSE_ICE_CREAM` (`67.1%`) ve `SENSE_INDUSTRIAL_FREEZING` (`11.9%`). `has_agentive=True`, `has_possessive_3sg=True`.

**Durum C — Girdi: `"yapmamalı"` (Saf Katman Ayrımı Kanıt Örneği)**
1. **Katman 1 (`segment_word` — Saf Yüzey):** Yalnızca **2 benzersiz yüzey dalı** üretir:
   - Dal 1: `yap + -ma + -malı`
   - Dal 2: `yap + -ma + -ma + -lı`
2. **Katman 2 (`score_segmentations` — İşlev ve Morfotaktik):**
   - `yap[VERB] + -ma[NEGATION] + -malı[NECESSITATIVE]` → $P_{\text{morph}} = 0.950$, $P_{\text{econ}} = 0.705 \implies$ **`P = 95.9%`** (1. sıra!)
   - `yap[VERB] + -ma[NEGATION] + -ma[VERBAL_NOUN] + -lı[WITH_ATTR]` → sözdizimsel olarak imkânsız değil (olumsuz eylem adı + `-lı`), fakat düşük olasılıklı ikincil dal: **`P = 4.1%`**.
   - Çift olumsuzluk (`NEG -> NEG -> WITH_ATTR`) ve POS ihlalli tüm diğer açılımlar (`VN -> NECESSITATIVE`, `VN -> NEG -> WITH_ATTR`, `VN -> VN -> WITH_ATTR`) → **`P = 0.0%`**.

**Durum B — Girdi: `"Soğuk Hava Dondurma Tesisi"`**
1. **Katman 1 & 2 (`"dondurma"`):** Kelime tek başına iken `SENSE_ICE_CREAM` (`0.85`) > `SENSE_INDUSTRIAL_FREEZE` (`0.15`).
2. **Katman 3 (`analyze_phrase`):**
   - Sağdaki `"Tesisi"` `CONTAINER_HEAD` (sonunda `-si [POSSESSIVE_3SG]` var); bağlam kelimeleri arasında `"soğuk"`, `"hava"`, `"tesis"` bulunuyor.
   - `SENSE_INDUSTRIAL_FREEZE` için `context_boost_keywords` 3 kez eşleşiyor → `0.15 × 2.5 = 0.375` (veya çoklu-anahtar ile baskın), bu sırada sol tamlayandaki endüstriyel bağlam `food.bakery_dessert` dalını bastırıp **`services.business.industrial` (Sanayi ve Üretim)** yönünü güçlendiriyor.

---

### Örnek 2: `"İş Bankası Müzesi"`
1. **Katman 1 & 2:**
   - `"İş"` (`UNKNOWN / DOMAIN_MODIFIER`)
   - `"Bankası"`: `banka [NOUN, CONCRETE_HEAD]` + `-sı [POSSESSIVE_3SG]` → `services.finance_legal.banks`, çok-kelimeli `"İş Bankası"` → `services.finance_legal.banks.isbank` (taban ağırlık `0.92`)
   - `"Müzesi"`: `müze [NOUN, CONCRETE_HEAD]` + `-si [POSSESSIVE_3SG]` → `culture.heritage.museums` (taban ağırlık `0.88`, `+0.04` iyelik sağ-baş bonusu → `0.92`)
2. **Katman 3 (`analyze_phrase`):**
   - Adım 1: Hukuki kabuk yok → `effective_head_idx = 2` (`"Müzesi"`).
   - Adım 3A: `"Müzesi"` bir `CONCRETE_HEAD` (`root_id = "culture"`).
   - Solundaki `"İş Bankası"` (`root_id = "services" != "culture"`): farklı ontoloji kökünde olduğu için **`SUPPRESSED_POSSESSOR_MODIFIER`** (`role_weight_multiplier = 0.30`) olarak işaretlenir.
   - **Nihai Kanıt Çıktısı:**
     - `Müzesi` → `culture.heritage.museums` (**ağırlık=0.92**; `role=PRIMARY_CONCRETE_HEAD`, kök=`müze` + `-si [POSSESSIVE_3SG]`)
     - `İş Bankası` → `services.finance_legal.banks.isbank` (**ağırlık=0.28**; `role=SUPPRESSED_POSSESSOR_MODIFIER before concrete head 'Müzesi'`)
   - **Sonuç:** `services` kökü `min_descent_confidence` (`0.45`) altında kaldığı için **asla açılmaz**! Yalnızca **`Kültür > Müzeler ve Tarihi Mekanlar > Müzeler`** döner.

---

### Örnek 3: `"CRN Sigorta Aracılık Hizmetleri Limited Şirketi"`
1. **Katman 1 & 2:**
   - `"CRN"`: Sözlükte yok → `PROPER_OR_AMBIGUOUS`.
   - `"Sigorta"`: `sigorta [NOUN, DOMAIN_MODIFIER]` → `services.finance_legal.insurance` (taban ağırlık `0.88`).
   - `"Aracılık"`: `aracı [NOUN]` + `-lık [NESS_ABSTRACTION]`.
   - `"Hizmetleri"`: `hizmet [NOUN, CONTAINER_HEAD]` + `-ler [PLURAL]` + `-i [POSSESSIVE_3SG]`.
   - `"Limited"`: `LEGAL_SHELL`.
   - `"Şirketi"`: `şirket [NOUN, LEGAL_SHELL]` + `-i [POSSESSIVE_3SG]`.
2. **Katman 3 (`analyze_phrase`):**
   - Adım 1: Sağdan `"Şirketi"` ve `"Limited"` → `PEELED_LEGAL_SHELL` (`× 0.0`) soyulur; **`effective_head_idx = 3` (`"Hizmetleri"`)**.
   - Adım 3B: `"Hizmetleri"` bir **`TRANSPARENT_CONTAINER_HEAD`** olduğundan solundaki alan tamlayanı aranır; index `1`'deki `"Sigorta"` (`DOMAIN_MODIFIER`) bulunur!
   - `"Sigorta"` → `GOVERNING_DOMAIN_MODIFIER` (**`role_weight_multiplier = 1.05`**, nihai ağırlık `min(0.95, 0.88 * 1.05) = 0.92`).
   - **Sonuç:** Yalnızca şirket veya hizmet yerine kesin biçimde **`Hizmetler > Finans ve Hukuk > Sigorta Acenteleri`** atanır.

---

### Örnek 4: `"Balık Restoranı"` ve `"Kızılcahamam Anadolu Lisesi"`
- **Problem Önleme Testi:** Eğer sol tamlayanı körlemesine bastırsaydık `"Balık Restoranı"` sadece `Restoranlar` olurdu, `"Balık Restoranları"`na inemezdi!
- **Katman 3 Çözümü (Adım 3A-i):**
  - `"Balık Restoranı"`: Sağdaki baş `"Restoranı"` (`food.restaurants`, `CONCRETE_HEAD`). Soldaki `"Balık"` (`food.restaurants.fish`) kontrol edilir: `"food.restaurants" in ancestors_by_id["food.restaurants.fish"]` → **`True`** (aynı dalın alt türü!). Bu yüzden `"Balık"` bastırılmaz (`role_weight_multiplier = 1.0`, `GOVERNING_DOMAIN_MODIFIER`). Sonuç: **`Yeme & İçme > Restoranlar > Balık Restoranları`**.
  - `"Kızılcahamam Anadolu Lisesi"`: Sağdaki `"Lisesi"` (`education.schools.high_schools`, `CONCRETE_HEAD`). `"Anadolu"` / `"Anadolu Lisesi"` aynı dalın alt düğümü (`education.schools.high_schools.anadolu`) olduğundan korunur. Sonuç: **`Eğitim > Okullar > Liseler > Anadolu Liseleri`**.

---

### Örnek 5: `"Savaş Erkek Kuaförü"`
1. **Katman 1 & 2:**
   - `"Savaş"`: sözlükte çok-anlamlı (`PROPER_NAME` öncül `0.55`, `MILITARY_OR_HERITAGE` öncül `0.45`).
   - `"Erkek Kuaförü"`: `CONCRETE_HEAD` (`services.personal_care.hair.mens`, ağırlık `0.92`).
2. **Katman 3 (Adım 4):**
   - `"Savaş"` kelimesi `effective_head_idx` (`"Kuaförü"`) öncesinde yer aldığı için `PROPER_NAME` hipotezi `× 2.2` güçlendirilir (`0.55 * 2.2 = 1.21` vs `0.45`), **`PROPER_MODIFIER`** rolü atanır.
   - Sağdaki `"Erkek Kuaförü"` ise **`PRIMARY_CONCRETE_HEAD`**.
   - **Sonuç:** **`Hizmetler > Kişisel Bakım > Kuaförler ve Berberler > Erkek Berberleri`**.

---

### Örnek 6: `"Türkiye İş Bsnkası"` ve Dinamik `"ğirmek"`
1. **`"Türkiye İş Bsnkası"` (Katman 4):**
   - `"Bsnkası"` için doğrudan `score_word_lattice("bsnkası")` çağrılır → `"bsnka"` kök sözlüğünde olmadığı için `[]` döner.
   - Katman 4 (`len = 7 >= 5`) Prefix Trie içinde baş/son harf uyumlu distance-1 aday arar → `banka` (mesafe=1, `s ↔ a` tek harf hatası) bulunur.
   - `word_modified_1 = "bankası"` oluşturulur ve aynı `score_word_lattice("bankası")` çağrılır → `banka [CONCRETE_HEAD] + -sı [POSSESSIVE_3SG]` (`prob=0.98`, `is_typo_corrected=True`, ağırlık çarpanı `0.80` → `0.88 * 0.80 = 0.704`).
   - Kanıt açıklaması: `"Typo-corrected 'Bsnkası' -> 'bankası' (root='banka' + '-sı [POSSESSIVE_3SG]')"`.
2. **Dinamik Kök Ekleme (`register_root(RootEntry(surface="ğir", lemma="ğir", pos="VERB", head_role="DOMAIN_MODIFIER"))`):**
   - Herhangi bir ek kural veya regex eklenmeden `segment_word("ğirmek")` çağrılır.
   - Katman 1 Prefix Trie'da `"ğir"`'i bulur; kalan `"mek"` ünlü uyumuna (`i` ince → `e` ince) uyduğu için **`ğir + -mek[INFINITIVE]`** dalını üretir.
   - Katman 2 `"ğir"`'in `pos="VERB"` olduğunu görünce `P_attach = 1.0` verir ve geçerli fiil mastarı olarak kabul eder.

---

## 9. Mevcut Kod Tabanına Entegrasyon Planı

### 9.1 Yeni Modül: `src/poi_classifier/domain/turkish_morphosyntax.py`
- Yukarıdaki tüm sınıfları (`RootLexicon`, `RootFirstMorphemeSegmenter`, `MorphotacticAndSenseScorer`, `TypoAndLoanwordWrapper`, `CompoundNPAndContextResolver`) içerir.
- **`bootstrap_lexicon_from_ontology(specs, include_turkish_dictionary=True)`:** `TURKIYE_ONTOLOGY_SPECS` içindeki tüm tekil kök anahtar sözcükleri otomatik tarar, varsayılan olarak:
  - `depth <= 2` veya bilinen mekan adı başlıklarını `CONCRETE_HEAD`,
  - `_CONTAINER_HEAD_LEMMAS` (`hizmet`, `merkez`, `salon`, `tesis`, `kurum`, `ev`, `yer`, `ofis`, `büro`, `mağaza`, `atölye`, `kulüp`, `stüdyo`) kümesini `CONTAINER_HEAD`,
  - `_LEGAL_SHELL_LEMMAS` (`limited`, `şirket`, `anonim`, `sanayi`, `ticaret`, `holding`, `grup`, `şube`, `ltd`, `şti`) kümesini `LEGAL_SHELL`,
  - `_ADDRESS_HEAD_LEMMAS` (`cadde`, `sokak`, `bulvar`, `mahalle`, `apartman`, `site`, `blok`) kümesini `ADDRESS_HEAD`
  olarak etiketler; ardından **`load_turkish_root_dictionary(...)`** ile çevrimdışı Zemberek-NLP (`resources/lexicon/zemberek-master-dictionary.dict`, Apache 2.0, ~25.785 benzersiz Türkçe kök) sözlüğünü yükler. Mevcut ontoloji kökleri kopyalanmaz; yalnızca `InverseHarmony`, `Doubling`, `LastVowelDrop`, `Voicing`/`NoVoicing` ses bayraklarıyla zenginleştirilir. Katman 4 yazım düzeltmesi (`typo_candidate_roots()`) hız ve yüksek kesinlik için yalnızca anlam taşıyan POI kökleri üzerinde çalışır.

### 9.2 `src/poi_classifier/hierarchy/evidence_classifier.py` Entegrasyonu
- `KnowledgeGuidedHybridInducer.__init__` içine `use_morphosyntax_resolver: bool = True` parametresi eklenir ve `CompoundNPAndContextResolver` başlatılır.
- `_extract_name_signals(self, name: str)` içinde:
  1. `np_analysis = self.morphosyntax.analyze_phrase(name)` çalıştırılır.
  2. Mevcut keyword/span eşleşmeleri ile Katman 3'ün `PhraseTokenAnalysis` rolleri hizalanır:
     - İlgili span tamamen `PEELED_LEGAL_SHELL` ise bastırılır.
     - İlgili span `ADDRESS_HEAD` tarafından kapsanıyorsa yalnızca adres başı kalır (Rule A ile %100 uyumlu biçimde genişletilmiş).
     - İlgili span `SUPPRESSED_POSSESSOR_MODIFIER` içinde kalıyorsa (ve sağ-başla **farklı kök** ilişkisine sahipse, örn. `"İş Bankası Müzesi"` içindeki `"İş Bankası"`), ağırlığı `× 0.30` ile indirgenir ve kanıt `reason` metnine `"Morphosyntax: possessor/modifier discounted before concrete head 'Müzesi'"` eklenir.
     - İlgili span `GOVERNING_DOMAIN_MODIFIER` içinde kalıyorsa (`"CRN Sigorta Aracılık Hizmetleri Ltd. Şti."` içindeki `"Sigorta"`), `× 1.05` çarpanla güçlendirilir ve `"Morphosyntax: domain modifier governing container head 'Hizmetleri'"` açıklaması yazılır.
  3. Eğer hiçbir kelime düz keyword eşleşmesi üretemediyse Katman 4 yazım düzeltme kurtarmaları (`is_typo_corrected=True`) düşük-orta ağırlıkla (`~0.70`) `EvidenceSignal` olarak eklenir.

### 9.3 `src/poi_classifier/candidate_extraction/morphological_phrases.py` ve `turkish_nlp.py`
- `turkish_nlp.py` içindeki mevcut `extract_agentive_stem` ve iyelik soyucu fonksiyonlar geriye dönük uyumluluk için korunur; ancak yeni `turkish_morphosyntax.py` tarafından desteklenen tüm yapım/çekim zincirlerini kullanacak şekilde köprülenebilir.

### 9.4 Deney Stüdyosu (`src/poi_classifier/api/experiment_lab.py` & `frontend/src/components/PipelineLab.tsx`)
- `POISignalInspectionDTO` ve `POIDecisionInspectionDTO` içine isteğe bağlı `morphosyntax_tokens: list[dict[str, str]]` alanı eklenerek arayüzdeki **"Adım 1"** ve **"POI Karar Müfettişi"** kartlarında her kelimenin:
  - Ayrıştırılmış kök+ek izi (`don-dur-ma` vs `dondurma + cı + sı`),
  - Tamlamadaki rolü (`PRIMARY_CONCRETE_HEAD`, `SUPPRESSED_POSSESSOR_MODIFIER`, `TRANSPARENT_CONTAINER_HEAD`, `PEELED_LEGAL_SHELL`),
  - Çarpan katsayısı (`×1.00`, `×0.30`, `×0.00`)
  görsel rozetlerle (tag) kullanıcıya gösterilir.

---

## 10. Doğrulama ve Birim Test Senaryoları (`tests/test_turkish_morphosyntax.py`)

Uygulama tamamlandığında aşağıdaki 12 birim testinin tamamı yazılmalı ve yeşil (`PASSED`) olmalıdır:

1. **`test_root_first_lattice_generates_don_and_dondurma_without_phantom_roots`**
   - `"dondurmacı"`, `"dondurmacılar"`, `"dondurmacısı"` ve saf ASCII `"Dondurmaci"` için `segment_word` çıktısında tekrar olmadan tam 2 benzersiz yüzeysel dal (`don + ...` ve `dondurma + ...`) dönmeli; `"dondur"` kökü hiç üretilmemelidir.
   - `"caddesinde"` için `cadde + -si + -nde` ve `"sinema"` için yalnızca `sinema` dönmeli, `"sin-e-ma"` üretilmemelidir.
2. **`test_pure_layer1_surface_split_and_layer2_disambiguation_for_yapmamali`**
   - Katman 1 (`segment_word("yapmamalı")`) işlev-kör biçimde tam 2 benzersiz yüzeysel dal üretmelidir: `yap + -ma + -malı` ve `yap + -ma + -ma + -lı`.
   - Katman 2 (`score_segmentations`) işlevleri açtığında `yap[VERB] + -ma[NEGATION] + -malı[NECESSITATIVE]` 1. sırada (`> 0.85`) kazanmalı; `yap[VERB] + -ma[NEGATION] + -ma[VERBAL_NOUN] + -lı[WITH_ATTR]` düşük olasılıklı ikincil dal olarak kalmalı; çift olumsuzluk ve POS ihlalli dallar `0.0` düzeyine inmeli.
3. **`test_dynamic_custom_root_registration`**
   - Sözlüğe çalışma zamanında `RootEntry(surface="ğir", lemma="ğir", pos="VERB", head_role="DOMAIN_MODIFIER")` eklendiğinde Katman 1 `segment_word("ğirmek")` → yüzey eki `["mek"]`, Katman 2 ise `["INFINITIVE"]` üretmelidir.
   - Eşsesli kök (`gül` hem `NOUN` hem `VERB`) `"gülme"` için Katman 1'de tek yüzeysel dal (`gül + -me`) üretmeli, POS ayrımını Katman 2'de yapmalıdır.
   - `"su"[NOUN] + "-mak"[INFINITIVE]` hipotezinin `morphotactic_prob` skoru `<= 0.01` olmalıdır.
4. **`test_morphotactic_scorer_penalizes_negation_before_agentive`**
   - `"dondurmacı"` puanlamasında `NEGATION(-ma) -> AGENTIVE(-cı)` dalı `< 0.02` almalı; `dondurma[NOUN] + -cı[AGENTIVE]` dalı kazanmalı (`> 0.50`); `don[VERB] + -dur[CAUSATIVE] + -ma[VERBAL_NOUN] + -cı[AGENTIVE]` ise orta seviyede canlı kalmalıdır.
   - `"Soğuk Hava Dondurma Tesisi"` bağlamında endüstriyel işlem anlamı dondurma tatlısı anlamını geçmelidir.
5. **`test_compound_np_concrete_head_suppresses_left_institution`**
   - `"İş Bankası Müzesi"` sınıflandırması **yalnızca** `[("Kültür", "Müzeler ve Tarihi Mekanlar", "Müzeler")]` dönmeli; `İş Bankası` kanıtta bastırılmış tamlayan olarak kalıp ikinci kök açmamalıdır.
   - `"DenizBank Universal Aksaray Hastanesi ATM"` yalnızca *Bankalar* kökünü seçmelidir.
6. **`test_compound_np_transparent_container_head_promotes_left_domain_modifier`**
   - `"CRN Sigorta Aracılık Hizmetleri Limited Şirketi"` için `Limited Şirketi` soyulmalı (`PEELED_LEGAL_SHELL`), `Hizmetleri` saydam baş sayılmalı ve sonuç `[("Hizmetler", "Finans ve Hukuk", "Sigorta Acenteleri")]` olmalıdır.
7. **`test_compound_np_preserves_same_branch_subtype_modifiers`**
   - `"Balık Restoranı"` → `[("Yeme & İçme", "Restoranlar", "Balık Restoranları")]` ve `"Kızılcahamam Anadolu Lisesi"` → `[("Eğitim", "Okullar", "Liseler", "Anadolu Liseleri")]` olarak tam yaprağa inmelidir (sağ-baş koruması aynı daldaki alt türü ezmemelidir).
8. **`test_typo_fallback_recovers_distance1_roots`**
   - `"Türkiye İş Bsnkası"` içindeki `"Bsnkası"` kelimesi Katman 4 üzerinden `banka + -sı` olarak kurtarılmalı (`is_typo_corrected=True`) ve doğru kategoriye yönlenmelidir; düz sözcük `"bankası"` ise yavaş yola hiç düşmemelidir.
9. **`test_consonant_lenition_and_proper_name_context_disambiguation`**
   - Ünsüz yumuşaması (`kebabı` → `kebap`, `sokağı` → `sokak`) ve ön-konum özel ad ayrımı (`"Savaş Erkek Kuaförü"` → `Erkek Berberleri`) doğrulanmalıdır.
10. **`test_algorithmic_vowel_drop_directional_elision_and_accusative`**
   - `"şehrinde"` (iki geçerli dal: `şehir + -i[POSSESSIVE_3SG] + -nde[LOCATIVE]` ve `şehir + -in[POSSESSIVE_2SG] + -de[LOCATIVE]`), görünmeyen köklerde algoritmik ünlü düşmesi (`neslinde`, `hükmü`, `zehre`, `kutbu`), `-(y)I` / `-nI` belirtme durumu (`arabayı`, `arabasını`), yön düşmesi (`içerde`/`içeride`) ve ünlü uyumu reddi (`kelebekler` ✓ vs `kelebeklar` ✗) doğrulanmalıdır.
11. **`test_zemberek_full_dictionary_phonology_doubling_and_inverse_harmony`**
   - Zemberek sözlüğünden >20.000 benzersiz Türkçe kökün yüklendiği; ters ünlü uyumu (`saati`, `saatler`, `petrolü`, `alkolsüz`, `kalbi`, `harfi`), ünsüz türemesi (`hakkı`, `sırrı`, `affı`, `tıbbı`) ve saf ASCII POI adlarında (`Muzesi`, `Kuaforu`) Türkçe kök önceliğinin korunduğu doğrulanmalıdır.
12. **`test_abbreviation_guard_and_atmamali_with_optional_atma_root`**
   - `"ATM"` tek başına eşleşirken `"atmamalı"` için `"atm"` kısaltmasının araya girmemesi (`at + -ma + -malı`, `at + -ma + -ma + -lı`) ve sözlükte `"atma"` kökü varken 4 yüzey dalının Katman 2'de doğru sıralanması doğrulanmalıdır.

---

## 11. Uygulama Fazları (Öncelik Sırası)

1. **Faz 1 — Çekirdek Veri Yapıları, Katman 0 (`RootLexicon`) & Katman 1 (`RootFirstMorphemeSegmenter`):**
   - Prefix Trie, otomatik ünsüz yumuşaması / ünlü düşmesi, Türkçe ses uyumu denetleyicisi ve tüm ek envanterinin yazılması.
2. **Faz 2 — Katman 2 (`MorphotacticAndSenseScorer`):**
   - Kök-ek uyumu, morfotaktik geçiş matrisi, $P_{\text{econ}}$ ve çoklu anlam normalizasyonu.
3. **Faz 3 — Katman 3 (`CompoundNPAndContextResolver`) + Katman 4 (`TypoAndLoanwordWrapper`) + `EvidenceClassifier` Entegrasyonu:**
   - Kabuk soyma, somut/saydam baş rolü, bağlam WSD, `process(word_modified)` yazım hatası kurtarma ve `tests/test_turkish_morphosyntax.py` + tüm mevcut testlerin (`pytest`) ve benchmark/gold-eval koşularının doğrulanması.
4. **Faz 4 — Deney Stüdyosu (`PipelineLab`) Morfosentaktik İz Görselleştirmesi:**
   - Adım 1 ve POI Karar Müfettişi kartlarında kelime ayrıştırma dallarını ve tamlama rollerini şeffaf rozetlerle gösterme.
