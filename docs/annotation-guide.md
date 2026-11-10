# Pilot aday inceleme yönergesi

**Amaç:** Aday terimlerin Türkiye'deki POI türleri taksonomisinde kavram adayı
olmaya uygun olup olmadığını ve inceleme yönergesinin anlaşılırlığını keşif
amaçlı değerlendirmek. Bu küçük pilot, yöntemlerin genel başarısını ölçmez.

## İncelenecek dosya

[Aday inceleme şablonu](../experiments/pilots/annotation-template.csv),
[pilot manifestinde](../experiments/pilots/food-and-beverage-seed-2026.json)
kaydedilen aynı 24 POI'den elde edilmiştir. Şablonda her adayın etiketi,
destek sayısı ve destekleyen POI adları bulunur. Yöntem adı, kaynak alanı ve
AnythingPOI `tier1`/`tier2` etiketleri gösterilmez. Bu tam körleme değildir;
aday etiketi veya örnek POI adları kullanılan yönteme dair ipucu verebilir.

Önemli: şablon, AnythingPOI `cuisine` sütununun kaynaklar arasında kategoriye
yakın değerler taşıdığı keşfedilmeden önce hazırlanmıştı. Bu nedenle şablon
aday çıkarma yöntemlerini puanlamak için kullanılmamalı; yalnızca o küçük
örnekteki adayları ve alanın semantiğini incelemek için kullanılmalıdır.

Birden fazla değerlendirici kullanılacaksa her biri için şablonun ayrı kopyasını
oluşturun. Boş şablonu değiştirmeyin. Tamamlanan kopyaları `experiments/pilots/`
altında ayrı dosyalar olarak saklayın.

## Alanlar ve etiketler

- `semantic_role`: `place_type`, `cuisine_or_product`, `brand_or_venue`,
  `geographic_or_address`, `generic_fragment`, `other` veya `uncertain`.
- `place_type_candidate`: Bu ifade, tekil işletme adı olmaktan öte, bir POI
  türünü (ör. kafe veya pideci) adlandırıyor mu? `yes`, `no` veya `uncertain`.
- `include_in_taxonomy`: Kullanıcıya dönük mekân türleri taksonomisinde bu
  kavramın bulunması yararlı olur mu? `yes`, `no` veya `uncertain`.
- `notes`: Belirsizlik veya karar gerekçesi.

Bir ürün/yemek adı otomatik olarak mekân türü sayılmaz. Örneğin yiyecek adı,
ancak belirli mekân türünü anlamlı biçimde tarif ettiği durumda tür adayı
olabilir. Bir işletme veya marka adı tür değildir. POI örnekleri adın
bağlamını değerlendirmek içindir; tek başlarına kategori kanıtı sayılmazlar.

`place_type_candidate=no` olanlar için `include_in_taxonomy=no` seçin.
Karar verilemiyorsa `uncertain` kullanın; zorla olumlu/olumsuz sınıfa atamayın.
Bu aşamada ebeveyn kategori veya hiyerarşi derinliği önermeyin.

## Değerlendirme ve sınırlar

Değerlendiriciler birbirlerinin cevaplarını görmeden bağımsız karar vermelidir.
Birden fazla değerlendirici varsa önce ham uzlaşmayı ve etiket bazında
anlaşmazlıkları raporlayın; nihai kararları ancak bağımsız etiketleme bittikten
sonra birlikte uzlaştırın. Aday başına birkaç POI'lik bu pilotta bulunan
oranları tüm veri kümesine genellemeyin.

Bu çalışma, literatürde taksonomi yöntemlerinin ürettiği kavram/kenarları
bağımsız insan değerlendirmesiyle inceleme yaklaşımından esinlenir. Daha sonra
hiyerarşi kurulduğunda ebeveyn-çocuk ilişkileri ayrı bir görev ve ayrı bir
yönergeyle değerlendirilecektir.
