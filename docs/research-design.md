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

Her deney, kaynak adaptöründen gelen ortak POI temsili ile çalışır. Ad, mevcut
kategori etiketleri, açıklama/özellik alanları ve coğrafi çevre bilgisi ayrı
özellik grupları olarak ele alınır; deney koşulunda hangilerinin kullanıldığı
açıkça kaydedilir.

Mevcut AnythingPOI `tier1`/`tier2` etiketleri bir kaynak koşulunda kullanılabilir,
ancak etiketleri kullanmayan metin tabanlı keşif koşulundan çıkarılmalıdır.
Etiketler hem giriş hem değerlendirme referansı yapılırsa veri sızıntısı ve
döngüsel değerlendirme oluşabilir. Kaynak etiketleri altın standart kabul
edilmemelidir; kayıt kalitesi ve etiket güvenilirliği ayrıca incelenmelidir.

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
   algoritmaları ayrı yöntem bileşenleri olarak uygular. Aday ilişki türü
   (ör. `is-a`) ile kaynak verideki diğer bağlar birbirine karıştırılmaz.
6. **Normalleştirme ve destek:** Eşanlamlı/çok dilli etiketler gözden geçirilir;
   her kavram için destekleyen POI kimlikleri, kaynaklar ve gerekçe saklanır.
7. **Değerlendirme:** Yapı ölçütleri ile insan değerlendirmesini birlikte
   kullanır; yalnızca kaynak etiketlerini tekrar üretmeyi başarı saymaz.

Bu ayrım, otomatik taksonomi çalışmalarında görülen terim/kavram çıkarımı,
hiyerarşik ilişki kurma ve düğüm etiketleme aşamalarıyla; POI kategorisi
tahminini ele alan çalışmalardaki sınıflandırma probleminden yararlanır.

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
5. Aynı POI örneklerinde aday kavramları ve hiyerarşi kenarlarını insanlara
   değerlendirterek yönergeyi ve ölçütleri kalibre et.

Bu pilot, tam ölçekli otomatik üretimden önce veri alanlarının gerçekten hangi
kavramları desteklediğini ve akademik deney için insan değerlendirmesinin
kapsamını gösterir.

### Yapılandırılmış alan baseline'ı

İlk kod baseline'ı, seçilmiş yapılandırılmış alanlarda tekrarlanan değerleri
POI desteği ve kaynak alanıyla birlikte aday terim olarak listeler. Varsayılan
olarak yalnızca `cuisine` kullanılır; `tier1` ve `tier2` açıkça seçilmedikçe
aday üretimine girmez. Bu modül kategori hiyerarşisi kurmaz ve adayları doğru
kabul etmez; farklı alan koşullarını görünür kılmak ve insan incelemesine
başlangıç listesi vermek içindir.

24 POI'den oluşan, `Food_and_Beverage` bölümünde seed 2026 ile seçilmiş keşif
örnekleminde `cuisine` değerleri arasında `pub`, `turkish_restaurant`,
`candy_store`, `smoothie_juice_bar` ve `baseball_stadium` görüldü. Örneklerde
`tier2` ile anlamı örtüşmeyen kayıtlar da vardı. Bu küçük, dengeli örneklem
yaygınlık oranı tahmini değildir; yalnızca alanın gürültülü/heterojen olabileceği
hipotezini ve insan değerlendirmesi ihtiyacını gösterir. Sonraki karşılaştırma,
aynı POI kimlikleri üzerinde şu koşulları ayırmalıdır:

- yalnızca adlardan çıkarılan ifade adayları,
- yalnızca `cuisine` gibi yapılandırılmış öznitelik adayları,
- istenirse kaynak kategori etiketlerinin dahil edildiği etiketli koşul.

Her adayın hangi alandan geldiği ve kaç farklı POI tarafından desteklendiği
korunur. Bu aday listesinden doğrudan ebeveyn-çocuk ilişkisi türetilmez.
İlk ad baseline'ı tekrarlanan kesintisiz n-gramları üretir; Türkçe ekleri
otomatik budamaz, çünkü küçük pilotta bunun anlamsal olarak güvenli olduğu
gösterilmiş değildir. Sıklık, aday kalitesi yerine geçmez; marka ve yer adları
da sık tekrar edebilir. Daha gelişmiş bir phrase-mining yöntemi (ör. AutoPhrase)
ancak uygun dil/veri desteği ve etiketleme maliyeti incelendikten sonra
karşılaştırmaya eklenmelidir. AutoPhrase'in kaliteyi öğrenmek için pozitif ve
negatif phrase örnekleri ve bilgi tabanı sinyalleri kullandığı raporlanmıştır.

İlk aynı-örneklem karşılaştırmasının ayarları, 24 POI kimliği ve aday önizlemesi
[pilot manifestinde](../experiments/pilots/food-and-beverage-seed-2026.json)
saklanmıştır. Bu çıktı yöntem kalitesi sonucu değil, tekrar çalıştırma ve
inceleme için başlangıç kaydıdır.

## Literatür başlangıç noktaları

- HiExpan, tohum taksonomisini alan korpusla iteratif biçimde genişleten görev
  güdümlü bir yaklaşım sunar: [Shen et al., KDD 2018](https://doi.org/10.1145/3219819.3220115).
- TaxaMiner, küme hiyerarşisi üretimi, konu hiyerarşisi çıkarımı ve düğüm
  etiketlemeyi ayrı aşamalar olarak ele alan bir deney çerçevesi tanımlar:
  [Kashyap et al., 2005](https://doi.org/10.1504/IJWGS.2005.008052).
- Metinden taksonomi öğrenimi karşılaştırması, subsumption ve hiyerarşik
  kümeleme arasında kalite/derinlik ödünleşimini raporlar:
  [de Knijff et al., 2013](https://doi.org/10.1016/j.datak.2012.10.002).
- POI kategori tahmini çalışmaları, kategorileri POI özelliklerinden tahmin
  etme görevini inceler; bu görev tür taksonomisi üretimiyle ilişkili ama
  farklıdır: [Milias & Psyllidis, 2021](https://doi.org/10.1016/j.compenvurbsys.2021.101597).
