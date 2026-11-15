# Araştırma tasarımı: Türkiye POI taksonomisi

**Durum:** İlk araştırma tasarımı; literatür ve veri keşfi ilerledikçe
güncellenecektir. Buradaki seçimler nihai deney protokolü değildir.

## Araştırma problemi

Amaç, Türkiye'deki POI verilerinin adları, özellikleri ve mevcut etiketlerinden
hareketle Türkiye'de işe yarayan, yeterli ayrıntı düzeyinde bir mekân türleri
hiyerarşisi üretmek ve POI kayıtlarını bu hiyerarşiye bağlamaktır. İki çıktı
birbirinden ayrıdır:

1. **Tür taksonomisi:** `Yeme & İçme > Restoran > Balık Restoranı` gibi tür
   kavramları ve aralarındaki açıkça tanımlanmış ilişkiler.
2. **POI sınıflandırması:** `Hamsici Osman'ın Yeri` gibi bir mekân kaydının bir
   veya daha fazla uygun tür kavramına atanması.

İşletme adı veya marka adı, tek başına tür taksonomisinde alt sınıf değildir.
Örneğin “Hamsici Osman'ın Yeri”, “Hamsici” diye yeni bir tür dalı açmak için
yeterli kanıt sayılmamalıdır. Bununla birlikte, veri yaygın ve kullanıcı
açısından anlamlı bir türü (ör. hamsi sunan balık restoranları) destekliyorsa
bu tür ayrı bir kavram adayı olabilir. Bu kararın kanıtı tür örneklerinin
dağılımı ve insan değerlendirmesiyle gösterilmelidir.

## Araştırma soruları

- **RQ1:** Hangi POI özellikleri ve metin temsilleri Türkiye'ye özgü, anlamlı
  mekân türü adaylarını ortaya çıkarır?
- **RQ2:** Başlangıç taksonomisini genişletme yaklaşımı, sıfırdan hiyerarşi
  çıkarımına göre kapsama, doğruluk ve derinlik bakımından nasıl farklılaşır?
- **RQ3:** Hiyerarşi kurma yöntemi değiştiğinde taksonomi kalitesi nasıl
  etkilenir; diğer bileşenler sabit tutulduğunda bu etki ölçülebilir mi?
- **RQ4:** Hangi ayrıntı düzeyinden sonra yeni alt türler yeterli veri desteği
  veya kullanıcı yararı sağlamaz?

## Girdi koşulları

Her deney, kaynak bağlantıları ve adaptörlerinden gelen ortak POI temsili ile
çalışır. Sistem farklı API'lerden ve web scraping kaynaklarından beslenebilir;
tek bir sağlayıcıya bağlı değildir. Ad, mevcut kategori etiketleri,
açıklama/özellik alanları ve coğrafi çevre bilgisi ayrı özellik grupları olarak
ele alınır; deney koşulunda hangilerinin kullanıldığı açıkça kaydedilir.
Kayıtlar eşleştirilip birleştirilse bile her alan değerinin kaynak kökeni
korunur.

POI'nin ortak çekirdek alanları küçük tutulur; yalnızca bazı POI türlerinde
anlamlı olan bilgiler genişletilebilir, kaynaklı öznitelik gözlemleri olarak
saklanabilir. Özniteliklerin mevcut olması, onların otomatik olarak taksonomi
çıkarımında kullanılacağı anlamına gelmez: her deney koşulu kullanılacak alan
gruplarını açıkça belirtir. Değişebilen değerler geçmiş gözlemleri silinmeden
tutulmalı; gerçek dünyadaki geçerlilik zamanı ile sistemin bu değeri kaydettiği
zaman ayrılmalıdır. Kaynağın alınma tarihi, bir değişikliğin gerçek dünyada ne
zaman gerçekleştiğini tek başına kanıtlamaz. Bu ayrım veri alım tasarımında
ayrıntılandırılmıştır.

Mevcut AnythingPOI `tier1`/`tier2` etiketleri bir kaynak koşulunda kullanılabilir,
ancak etiketleri kullanmayan metin tabanlı keşif koşulundan çıkarılmalıdır.
Etiketler hem giriş hem değerlendirme referansı yapılırsa veri sızıntısı ve
döngüsel değerlendirme oluşabilir. Kaynak etiketleri altın standart kabul
edilmemelidir; kayıt kalitesi ve etiket güvenilirliği ayrıca incelenmelidir.

AnythingPOI'nin `cuisine` sütunu şu aşamada güvenilir bir mutfak alanı gibi
kullanılamaz. Arşiv README'si bunu yemek POI'lerinin cuisine değerleri diye
açıklasa da tam veri taramasında Overture-only kayıtların **766.856** tanesinde
alan dolu bulundu; bu değerler arasında `shopping`, `restaurant`, `cafe`,
`accommodation` ve `motel` gibi açık kategori/mekân türü etiketleri var. Aynı
alan OSM-only kayıtların 6.198'inde, iki kaynakta eşleşmiş kayıtların
2.705'inde doluydu. Bu durum, alanın AnythingPOI sütununda kaynaklar arasında
aynı anlama gelmediğini veya kategori benzeri sinyal taşıdığını gösteriyor.
Tam dönüşüm/provenance kuralını kaynak kodundan henüz doğrulamadık.

OpenStreetMap'in kendi `cuisine` etiketi servis edilen yemek türünü tanımlar ve
restaurant/cafe gibi mekânlara eklenir. Ancak bu semantik, AnythingPOI'nin
aynı adlı birleştirilmiş sütununun tamamı için geçerli varsayılamaz. Bu nedenle
sütun varsayılan aday çıkarım alanı değildir. Onu kullanmak, bu veri sürümünde
çoğu Overture-only kayıtta kategoriye çok yakın bilgiyi girdi olarak vermek
olabilir; keşif amacıyla hazırlanmış pilotta da yöntem girdisi sayılmamalı,
yalnızca kaynak alanı denetimi olarak görülmelidir.

Mevcut 24 POI'lik çalışma, ad n-gramlarını ve kaynağı karışık `cuisine`
sütununu yan yana gösterdiği için yalnızca **akış/alan denetimi** sağlar; ikinci
koşulun kategori sızıntısı riski taşıması nedeniyle geçerli yöntem kıyaslaması
değildir. İleride iki etkiyi ayrı deneylerle ölçmeliyiz:

- **Algoritma karşılaştırması:** aynı sabit metin ve POI kümesi üzerinde farklı
  aday çıkarım yöntemleri.
- **Özellik ablation'ı:** aynı yöntem ve aynı POI kümesi üzerinde adlar ile
  adlar + provenance'ı doğrulanmış, kategori etiketini kopyalamayan metadata
  koşulları.

## Örneklem ve değerlendirme boyutu

24 kayıt; adaptörün, örneklemenin, çıktı biçiminin ve değerlendirme yönergesinin
çalıştığını görmek için yeterlidir. Yöntem performansını temsil etmek için
yeterli değildir: yalnızca bir veri bölümündendir, nadir türleri yakalama
olasılığı düşüktür ve `min_support=2` eşiği bu örnekte yalnızca iki kaydın aynı
ifadeyi taşımasını ister. Örnekte görülen aday sayıları veya oranları genellenemez.

Ana keşif deneyinde mümkünse daha büyük bir sabit veri kümesi; kaynak verinin
uzun kuyruğunu incelemek için de açıkça tanımlanmış ek bir stratifiye örneklem
kullanılmalıdır. Genel dağılım iddiaları doğal dağılıma uygun örnekten; az
görülen kategoriler hakkındaki analizler ise ayrı, tabakalı örnekten
çıkarılmalıdır. Bütün yöntemler aynı POI kimlikleriyle çalışmalıdır. Sabit bir
"doğru POI sayısı" yoktur; kapsam, nadir türleri bulma hedefi, hesaplama ve
insan etiketleme bütçesi belirlendikten sonra örneklem boyutu gerekçelendirilir.

Yöntemlerin birleştirilmiş aday listesinden kör/bağımsız bir örnek etiketlemek,
üretilen adayların ne kadarının geçerli tür olduğunu (precision) incelemeye
yardım eder. Bu tek başına recall ölçmez: hiçbir yöntemin önermediği doğru
kavramları görmek için bağımsız bir uzman listesi veya POI örneklerinin
bağımsızca incelenmesi gerekir. Bu nedenle 24 kayıtlık pilot sonuçlarına
performans metriği atfetmeyeceğiz.

İki temel problem koşulu ayrı tutulur:

- **Tohumlu genişletme:** Kullanıcı tarafından sağlanan başlangıç hiyerarşisi
  korunur ve veriyle genişletilir. HiExpan bu tür görev güdümlü genişletmeyi,
  terim çıkarımı, çocuk adaylarını bulma, çatışma çözümü ve genel yapı
  iyileştirmesi olarak ele alır.
- **Sıfırdan indüksiyon:** Başlangıç hiyerarşisi yoktur; kavram adayları ve
  ilişkiler veriden üretilir. Bu koşulun çıktısı tohumlu koşulla doğrudan aynı
  görevmiş gibi kıyaslanmamalıdır.

## Önerilen işlem hattı

1. **Kaynak adaptörü:** Dosya/API biçimini ortak POI kayıtlarına dönüştürür;
   ham değerleri ve kaynak kimliklerini korur.
2. **Veri kalite raporu:** Eksik/bozuk alanları, tekrarları, koordinat sorunlarını
   ve inceleme örneklerini sayar. Bu aşama kayıtları kendiliğinden silmez.
3. **Deney girdisi oluşturma:** Aynı POI kimliklerini yöntem karşılaştırmaları
   arasında yeniden kullanır. Kullanılan alanları ve örnekleme ayarlarını
   manifestte kaydeder.
4. **Kavram/terim adayları:** İsimlerden, açıklamalardan ve seçilmiş
   özniteliklerden adaylar çıkarır. Kaynak kategori etiketleri, ilgili deney
   koşulunun parçası değilse özellik metnine karıştırılmaz.
5. **Hiyerarşi kurma:** Tohumlu genişletme ve sıfırdan indüksiyon için uygun
   algoritmaları ayrı yöntem bileşenleri olarak uygular. İlk ilişki baseline'ı,
   POI destek kümelerinden asimetrik terim subsumption ilişkileri önerir;
   önerileri doğrulanmış `is-a` kenarı saymaz. Kaynak verideki diğer bağlar
   taksonomik ilişkilerle karıştırılmaz.
6. **Normalleştirme ve destek:** Eşanlamlı/çok dilli etiketler gözden geçirilir;
   her kavram için destekleyen POI kimlikleri, kaynaklar ve gerekçe saklanır.
7. **Değerlendirme:** Yapı ölçütleri ile insan değerlendirmesini birlikte
   kullanır; yalnızca kaynak etiketlerini tekrar üretmeyi başarı saymaz.

Bu ayrım, otomatik taksonomi çalışmalarında görülen terim/kavram çıkarımı,
hiyerarşik ilişki kurma ve düğüm etiketleme aşamalarıyla; POI kategorisi
tahminini ele alan çalışmalardaki sınıflandırma probleminden yararlanır.

Taksonomi çıktısında kategori düğümleri, ebeveyn-çocuk `is-a` kenarları ve POI
kategori atamaları ayrı kaydedilir. İlk veri modeli kategori yapısını tek
ebeveynli bir orman olarak, POI atamalarını ise çoklu etiketli olarak temsil
eder. Bu, okunabilir kategori yollarını korur ve kategori bulmayı POI
sınıflandırmasından ayırır. Çoklu ebeveynli kategori yapısına ancak veri/uzman
değerlendirmesi bunu gerektirirse geçilir.

Tohum veya üretilmiş taksonomi, `poi_classifier.taxonomy_io` içindeki JSON
biçimiyle yüklenip kaydedilebilir. Bir tohum dosyasında `nodes` ve `edges`
zorunludur; henüz POI ataması içermeyen başlangıç hiyerarşilerinde
`assignments` boş bırakılabilir. Böylece genişletme yöntemleri aynı
doğrulanmış hiyerarşi girdisini kullanabilir.

## Deney altyapısı ve karşılaştırılabilirlik

Araştırma hattı, sabit girdiler üzerinde değiştirilebilir yöntem adımlarına
sahip olmalıdır. İlk sürümde eklenti sistemi veya genel amaçlı bir workflow
motoru kurmak yerine, açık Python protokolleri ve birkaç basit bileşenle
başlamak yeterlidir. Bir deney yapılandırması en az şunları belirtmelidir:

- veri kümesi sürümü ve dosya özeti (checksum),
- adaptör ve kalite kontrol sürümü,
- örnekleme yöntemi, seed, bölüm adları ve seçilen POI kimlikleri,
- kullanılan POI alanları ve etiket sızıntısı kontrolü,
- her işlem adımının yöntem adı ve parametreleri,
- taksonomi çıktısı ve değerlendirme protokolü.

Bir algoritma karşılaştırmasında yalnızca ilgili bileşen değiştirilir; örnekler,
özellikler, ön işleme ve diğer parametreler sabit tutulur. Ablasyon koşulları da
tek seferde bir özellik grubunu veya modülü çıkarır. Böylece değişimin çıktıya
etkisi yorumlanabilir.

### Modüler deney hatları ve kavram-çıkarımsız yaklaşım

`poi_classifier.pipeline` modülü, literatürdeki iki temel taksonomi kurma
paradigmasını aynı `POI` örneklemi üzerinde yan yana karşılaştırılabilir biçimde
bir araya getirir:

- **Aşamalı terim merkezli hat (`StagedTaxonomyPipeline`):** Değiştirilebilir bir
  `CandidateExtractor` (ör. `NameNgramCandidateExtractor`,
  `MorphologicalPhraseCandidateExtractor`, `ExactNameCandidateExtractor`,
  `FieldValueCandidateExtractor` veya `CompositeCandidateExtractor`) ve isteğe
  bağlı bir `CandidateFilter` çıktısını, sıfırdan indüksiyon yapan bir
  `TaxonomyInducer` (`RelationGraphTaxonomyInducer`) veya tohum genişletme yapan
  bir `TaxonomyExpander` (`SubsumptionTaxonomyExpander`) bileşenine bağlar.
  İlişki önericisi katmanı (`SupportSubsumptionProposer`,
  `LexicalHeadSubsumptionProposer`, `HybridRelationProposer`) ayrı bir protokol
  üzerinden değiştirilebilir.
- **Kavram çıkarımı adımı içermeyen doğrudan kümeleme hattı
  (`DirectTaxonomyPipeline` / `HierarchicalClusteringTaxonomyInducer`):**
  *TaxaMiner* ve hiyerarşik kümeleme literatüründeki yaklaşıma paralel olarak
  önceden aday terim çıkarma aşaması çalıştırmaz; doğrudan `POI` kayıtlarını
  vektörleştirir, azalan kosinüs uzaklığı eşiklerinde çok düzeyli kümeleme yapar
  ve oluşan küme düğümlerini sonradan ayırt edici terimlerle etiketleyip POI'leri
  en özgül küme düğümlerine atar.

`compare_pipelines()` işlevi her iki paradigmadaki hatları aynı POI kümesi
üzerinde çalıştırır; yapısal özet metriklerini (`summarize_taxonomy_structure`) ve
varsa referans taksonomiye göre değerlendirme sonuçlarını (`evaluate_taxonomy`)
üretir.

`SupportSubsumptionProposer`, her aday terimin destek POI kimliklerini
kullanarak `P(parent | child)` ve `P(child | parent)` oranlarını hesaplar.
Çocuğun destek kümesi ebeveyn adayının içinde daha yüksek oranda yer alıyorsa
yönlü kenar önerisi üretir. Bu, metin korpuslarında kullanılan term
subsumption ailesinin POI desteğine uyarlanmış açıklanabilir ilk baseline'ıdır;
tek başına anlamsal `is-a` ilişkisini kanıtlamaz. Önerilen kenarlar, paylaşılan
POI örnekleri ve oranlarıyla insan incelemesine sunulmalıdır. Parametreler
deney manifestinde sabitlenmeli; başka ilişki çıkarım yöntemleri aynı adaylar
üzerinde karşılaştırılabilir. Literatürde subsumption ve hiyerarşik kümeleme
farklı kalite/derinlik ödünleşimleri gösterebildiğinden, yöntemler aynı görev ve
değerlendirme kümesiyle kıyaslanmalıdır
([de Knijff et al., 2013](https://doi.org/10.1016/j.datak.2012.10.002)).

İlk 500 POI'lik `Food_and_Beverage` akışında ad n-gramı çıkarımı 80 terim adayı
üretmiştir. Bu listede `Cafe` ve `Restaurant` gibi olası türlerin yanında `ve`,
`Yeri`, `Usta` ve `Unlu` gibi bağlaç, işletme adı parçası veya tek başına
belirsiz ifadeler de bulunur. İlk sürüm ilişki önericisi bu adayların tümüne
uygulandığında 13 kenar hipotezi üretmiş; `Ahmet > Ahmet Usta` ve `Salonu >
Kebap Salonu` gibi semantik açıdan şüpheli örnekler de çıkarmıştır. Bu, yalnızca
bu sabit örneklemin niteliksel denetimidir; yöntem başarısı veya tüm Türkiye
POI'lerine genellenebilirlik sonucu değildir.

Bu nedenle ilk deney akışı terim adaylarını önce insan değerlendirmesine sunar.
`hierarchy_pilot` komutu birinci aşamada aday etiketlerini, destek sayılarını ve
POI kanıtlarını inceleme CSV'sine yazar. İnceleme dosyasında hem
`place_type_candidate` hem de `include_in_taxonomy` olumlu işaretlenmeden bir
aday ilişki önericisine verilmez. Örneklem ve ayarlarla uyuşmayan veya eksik
karar içeren inceleme dosyası reddedilir. Böylece kavram keşfi ile
ilişki çıkarımı ölçülebilir ve ayrı aşamalar olarak kalır.

## Değerlendirme

Tek bir ölçüt taksonominin “doğru derinlikte” olduğunu gösteremez. İlk
değerlendirme planı:

- **Kapsama:** POI'lerin ne kadarı anlamlı bir tür kavramına atanabiliyor?
- **İlişki doğruluğu:** Örneklenmiş ebeveyn-çocuk kenarları uzmanlarca doğru,
  yanlış veya belirsiz olarak değerlendirildiğinde precision/recall/F1.
- **Etiket niteliği:** Kavram adı açık, ayırt edici ve Türkiye'deki kullanıma
  uygun mu?
- **Derinlik ve fayda:** Her derinlik seviyesinde kapsama ve uzman yararı nasıl
  değişiyor; desteklenmeyen veya işletme-özel dallar ne sıklıkta üretiliyor?
- **Kararlılık:** Seed veya örneklem değişince hangi kavram ve ilişkiler
  korunuyor?

İlk uygulanabilir nicel değerlendirme işlevi `poi_classifier.evaluation` içinde
yer alır. İnsanlarca gözden geçirilmiş bir referans taksonomiyle tahmin edilen
taksonomiyi normalize edilmiş tam kategori yolları üzerinden karşılaştırır;
düğüm, kenar ve tam POI ataması için ayrı precision/recall/F1 ve atama kapsamı
raporlar. Ayrıca hiyerarşik POI ataması ölçüsü, en özgül atamaların ata
kategorilerini de hesaba katar; böylece doğru üst dala ama farklı alt türe
atanan POI, düz atama ölçüsünde olduğu gibi bütünüyle yanlış sayılmaz. Bu
ancestor-closure yaklaşımı hiyerarşik precision/recall/F1 literatüründe
kullanılır ([Kiritchenko et al., 2006](https://svkir.com/papers/Kiritchenko-et-hierarchical-AI-2006.pdf)).
Katı yol eşleşmesi farklı ayrıntı düzeylerini hata sayar; kabul edilebilir
alternatifleri belirlemek için uzman incelemesinin yerine geçmez. Referans
taksonomi aynı değerlendirilen POI örneği ve açık bir etiketleme yönergesi
kullanılarak oluşturulmalıdır.

Kavram, `is-a` ilişkisi ve POI ataması için insan karar yönergesi
[taksonomi değerlendirme kılavuzunda](taxonomy-review-guide.md), kayıt biçimi
ise boş [inceleme şablonunda](../experiments/templates/taxonomy-review-template.csv)
tanımlanmıştır. Bu değerlendirme çalışması, yöntem kodundan bağımsız olarak
küçük bir örnek üzerinde yönergeyi kalibre etmekten başlamalıdır.

Uzman değerlendirmesinde yöntemlerin ürettiği kenarlardan körlenmiş/pool edilmiş
bir örneklem kullanılmalı; aynı POI örnekleri yöntemler arasında paylaşılmalı.
Başlangıçta küçük bir pilotla etiketleme yönergesi ve anlaşmazlık çözümü
denenmelidir. Taksonomi kalitesi ve derinliği arasında ödünleşim olabildiği
bildirildiğinden, derinlik tek başına başarı hedefi yapılmamalıdır.

## İlk uygulanabilir deney

1. Sabit seed ile her kaynak kategorisinden küçük, kimlikleri kaydedilmiş bir
   pilot örneklem üret.
2. Kaynak kategori etiketleri olmadan ad ve güvenle seçilmiş metin/öznitelik
   alanlarından kategori adaylarını incele.
3. İnsan tarafından gözden geçirilmiş küçük bir başlangıç hiyerarşisini
   belirle; bunu otomatik çıktı olarak değil, görev koşulu olarak kullan.
4. Basit, açıklanabilir bir genişletme baseline'ı kur ve önerilen çocuk
   kavramları destek POI'leriyle birlikte göster.
5. Aynı POI örneklerinde aday kavramları bağımsız insan değerlendirmesine
   sunarak aday yönergesini kalibre et; hiyerarşi kenarlarını daha sonra ayrı
   bir değerlendirme olarak ele al.

Bu pilot, tam ölçekli otomatik üretimden önce veri alanlarının gerçekten hangi
kavramları desteklediğini ve akademik deney için insan değerlendirmesinin
kapsamını gösterir.

### Yapılandırılmış alan baseline'ı

Yapılandırılmış alan baseline'ı, seçilmiş alanlarda tekrarlanan değerleri POI
desteği ve kaynak alanıyla birlikte aday terim olarak listeler. Alan seçimi
zorunludur; varsayılan olarak hiçbir alan alınmaz. `cuisine` ancak kaynak
provenance'ı doğrulandıktan sonra ayrı bir metadata koşulunda yeniden
değerlendirilebilir.
`tier1`, `tier2`, `osm_category` ve `overture_category(ies)` gibi doğrudan
kategori alanları temel keşif koşulundan çıkarılır. Bunlar ayrı bir etiketli
karşılaştırmada girdi olabilir, ancak o koşul etiketsiz keşif başarısı diye
raporlanamaz. Bu modül hiyerarşi kurmaz ve adayları doğru kabul etmez.

24 POI'den oluşan, `Food_and_Beverage` bölümünde seed 2026 ile seçilmiş küçük
akış kontrolü örnekleminde ham `cuisine` sütununda `pub`, `turkish_restaurant`,
`candy_store`, `smoothie_juice_bar` ve `baseball_stadium` görüldü. Örneklerde
`tier2` ile anlamı örtüşmeyen kayıtlar da vardı. Bu küçük, dengeli örneklem
yaygınlık oranı veya yöntem başarısı tahmini değildir; yalnızca alanın
heterojen olabileceği hipotezini ve insan değerlendirmesi ihtiyacını gösterir.
Bu pilotta `min_support=2`, yalnızca 24 kaydın 2'sinde görülmeyi gerektirir;
çıkan adaylar örnekleme ve eşik değişimine duyarlıdır. Sonraki karşılaştırma,
aynı daha geniş POI kümesi üzerinde şu koşulları ayırmalıdır:

- yalnızca adlardan çıkarılan ifade adayları,
- adlar ve hedef kategoriye yakın olmayan, önceden tanımlanmış betimleyici
  öznitelikler,
- provenance'ı doğrulanmış ve hedef etiketi kopyalamayan metadata alanlarını
  ekleyen koşul,
- istenirse doğrudan kaynak kategori etiketlerinin dahil edildiği ayrı koşul.

Her adayın hangi alandan geldiği ve kaç farklı POI tarafından desteklendiği
korunur. Bu aday listesinden doğrudan ebeveyn-çocuk ilişkisi türetilmez.
İlk ad baseline'ı tekrarlanan kesintisiz n-gramları üretir; Türkçe ekleri
otomatik budamaz, çünkü küçük pilotta bunun anlamsal olarak güvenli olduğu
gösterilmiş değildir. Sıklık, aday kalitesi yerine geçmez; marka ve yer adları
da sık tekrar edebilir. Daha gelişmiş bir phrase-mining yöntemi (ör. AutoPhrase)
ancak uygun dil/veri desteği ve etiketleme maliyeti incelendikten sonra
karşılaştırmaya eklenmelidir. AutoPhrase'in kaliteyi öğrenmek için pozitif ve
negatif phrase örnekleri ve bilgi tabanı sinyalleri kullandığı raporlanmıştır.

24 POI'lik çalışma yalnızca adaptör, örnekleme, aday biçimi ve inceleme
yönergesini uçtan uca denemek içindir; yöntem performansı kıyaslaması değildir.
Yöntem performansını değerlendirmek için aday çıkarımını daha geniş, aynı
örneklem üzerinde çalıştırmalı ve insan değerlendirmesi için adaylardan ayrı bir
değerlendirme örneklemi belirlemeliyiz. Aday listesinden örnekleme precision
hakkında bilgi verebilir; recall için yöntemlerin hiç önermediği geçerli
kavramları da bulabilecek bağımsız bir referans/inceleme gerekir.

İlk akış kontrolünün ayarları, 24 POI kimliği ve aday önizlemesi
[pilot manifestinde](../experiments/pilots/food-and-beverage-seed-2026.json)
saklanmıştır. Bu çıktı yöntem kalitesi sonucu değil, tekrar çalıştırma ve
inceleme için başlangıç kaydıdır. Adaylara yönelik inceleme yönergesi ve boş
[etiketleme şablonu](annotation-guide.md) ayrıca hazırlanmıştır.

## Literatür başlangıç noktaları

- HiExpan, tohum taksonomisini alan korpusla iteratif biçimde genişleten görev
  güdümlü bir yaklaşım sunar; değerlendirmesinde üretilen ebeveyn-çocuk
  kenarlarını bağımsız insan yargısıyla da inceler:
  [Shen et al., KDD 2018](https://doi.org/10.1145/3219819.3220115).
- TaxaMiner, küme hiyerarşisi üretimi, konu hiyerarşisi çıkarımı ve düğüm
  etiketlemeyi ayrı aşamalar olarak ele alan bir deney çerçevesi tanımlar:
  [Kashyap et al., 2005](https://doi.org/10.1504/IJWGS.2005.008052).
- Metinden taksonomi öğrenimi karşılaştırması, subsumption ve hiyerarşik
  kümeleme arasında kalite/derinlik ödünleşimini raporlar:
  [de Knijff et al., 2013](https://doi.org/10.1016/j.datak.2012.10.002).
- POI kategori tahmini çalışmaları, kategorileri POI özelliklerinden tahmin
  etme görevini inceler; bu görev tür taksonomisi üretimiyle ilişkili ama
  farklıdır: [Milias & Psyllidis, 2021](https://doi.org/10.1016/j.compenvurbsys.2021.101597).
- OpenStreetMap `cuisine` etiketinin amacı ve kapsadığı değer türleri:
  [Key:cuisine](https://wiki.openstreetmap.org/wiki/Key:cuisine).
- AnythingPOI'nin mevcut Tier-1/Tier-2 sınıflandırma yapısının veri kaynağı:
  [Zenodo veri kümesi kaydı](https://doi.org/10.5281/zenodo.20013733).
