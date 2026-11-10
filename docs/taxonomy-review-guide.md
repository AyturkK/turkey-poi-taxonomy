# Taksonomi ve POI atama değerlendirme yönergesi

**Amaç:** Üretilen tür kavramlarının, `is-a` ilişkilerinin ve POI atamalarının
Türkiye'deki mekân türlerini anlamlı ve yeterli ayrıntıda temsil edip
etmediğini bağımsız insan yargısıyla değerlendirmek.

## Değerlendirme birimi

Bir değerlendirme paketi sabit bir POI örneklemi, her POI için aynı kaynak
kanıtları ve karşılaştırılan yöntemlerin önerilerini içerir. Yöntemler arasında
aynı POI kimlikleri ve aynı kanıt alanları kullanılmalıdır. Kaynak sağlayıcının
hazır kategori etiketleri, bağımsız referans oluşturma koşuluna karıştırılmaz.

Kararlar şu üç birime ayrılır:

1. **Kavram:** Bu ifade, tekil işletme/marka değil, tekrar kullanılabilir bir
   mekân türünü mü adlandırıyor? Türkiye'de anlamlı bir alt tür olabilir mi?
2. **İlişki:** Verilen çocuk tür, önerilen ebeveyn türün bir çeşidi (`is-a`)
   midir? Ebeveyn-çocuk ilişkisinin yönü ve her iki kavramın anlamı okunur.
3. **Atama:** Görünen POI kanıtı, mekânı önerilen kategoriye yerleştirmeyi
   destekliyor mu? Kanıt yetersizse olumlu karar zorlanmaz.

## Karar kuralları

- `yes`, `no` ve `uncertain` kullanın. `uncertain`, kanıtın yetersiz veya
  anlamın muğlak olduğu durumlar içindir.
- İşletme adı veya marka adı kendiliğinden kategori değildir. Ancak adın
  içindeki bir ifade, birden fazla POI'de kullanılan anlaşılır bir mekân türü
  olduğunu gösteriyorsa kavram adayı olabilir.
- Türkiye'ye özgü türleri sırf genel taksonomide karşılığı yok diye reddetmeyin.
  Kararı kullanıcı için ayırt edicilik, mekân işlevi ve örneklerle destekleyin.
- Bir dalı daha derin yapmak için yalnızca ad benzerliğini yeterli görmeyin.
  Alt türün anlamlı bir ayrım oluşturup oluşturmadığını ve POI kanıtının bunu
  destekleyip desteklemediğini değerlendirin.
- POI birden fazla gerçek mekân işlevi taşıyorsa birden fazla uygun atamaya izin
  verin. Tek bir dalda atama yapılırken en özgül desteklenen kategoriyi seçin;
  üst kategoriler hiyerarşiden örtük olarak anlaşılır.
- Her karar için kısa gerekçe yazın; gerektiğinde POI kimliği veya kanıt alanını
  belirtin.

## Uygulama ve raporlama

En az iki değerlendirici birbirlerinin kararlarını görmeden aynı paketi inceler.
Önce bağımsız kararlar saklanır; uzlaşma ancak bundan sonra yapılır. Kavram,
ilişki ve atama kararları ayrı raporlanır. `uncertain` oranı, ham uzlaşma ve
karar türüne uygun değerlendiriciler arası uyum ölçüsü birlikte verilir.

Yöntemlerin birleşik öneri havuzundan kör örnek seçimi, üretilen adayların
precision'ını incelemeye yardım eder; tek başına recall ölçmez. Recall için
yöntem önerilerinden bağımsız POI örneklemesi veya bağımsız bir referans kavram
envanteri gerekir. Referans taksonomisi, değerlendiricilerin kanıtı inceleyip
uzlaşmasıyla oluşturulur; herhangi bir sağlayıcının kategorileri altın standart
kabul edilmez.

Değerlendirme satırlarını kaydetmek için boş
[şablonu](../experiments/templates/taxonomy-review-template.csv) kopyalayın;
her değerlendiriciye ayrı kopya verin.
