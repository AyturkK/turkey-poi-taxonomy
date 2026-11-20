# Türkiye POI Ontolojisi Etiketleme Rehberi (Codebook)

Bu rehber, kör altın değerlendirme setini (`gold-holdout-*.csv`) etiketleyen uzmanlar için geçerli `gold_concept_id` ve `gold_path` kodlarını listeler.

## `resolvable_from_evidence` Değerleri
- `yes`: Ad ve/veya dış gözlemlerden kesin alt kategori belirlenebilir.
- `ambiguous_stop_high`: Yalnızca üst/orta kategori belirlenebilir (ör. `Hasan'ın Yeri` -> `food.restaurants`).
- `unresolvable`: Verilen kanıtlardan kategori güvenle çıkarılamaz (sistem çekinmeli / abstain etmelidir; `gold_concept_id` boş bırakılır).

## Geçerli Kavram Kodları

| `concept_id` | Hiyerarşik Yol (`gold_path`) | Örnek Anahtar Sözcükler |
| --- | --- | --- |
| `food` | Yeme & İçme | - |
| `food.restaurants` | Yeme & İçme > Restoranlar | restoran, restaurant, lokanta, yemek, sofra, mutfak |
| `food.restaurants.fish` | Yeme & İçme > Restoranlar > Balık Restoranları | balık restoran, balık lokanta, balık evi, balık sofrası, balıkçı, balikci |
| `food.restaurants.fish.hamsici` | Yeme & İçme > Restoranlar > Balık Restoranları > Hamsici | hamsici, hamsi evi, hamsi sofrası, hamsi restoran |
| `food.restaurants.fish.midyeci` | Yeme & İçme > Restoranlar > Balık Restoranları > Midyeci | midyeci, midye evi |
| `food.restaurants.kebab` | Yeme & İçme > Restoranlar > Kebap ve Et Restoranları | kebap, kebapçı, kebap salon, et lokanta, et restoran, dürüm |
| `food.restaurants.kebab.ocakbasi` | Yeme & İçme > Restoranlar > Kebap ve Et Restoranları > Ocakbaşı | ocakbaşı, ocakbasi |
| `food.restaurants.kebab.donerci` | Yeme & İçme > Restoranlar > Kebap ve Et Restoranları > Dönerci | dönerci, döner, doner, iskenderci |
| `food.restaurants.kebab.kofteci` | Yeme & İçme > Restoranlar > Kebap ve Et Restoranları > Köfteci | köfteci, kofteci, köfte, kofte |
| `food.restaurants.kebab.kokorecci` | Yeme & İçme > Restoranlar > Kebap ve Et Restoranları > Kokoreççi | kokoreççi, kokorecci, kokoreç |
| `food.restaurants.kebab.tantunici` | Yeme & İçme > Restoranlar > Kebap ve Et Restoranları > Tantunici | tantunici, tantuni |
| `food.restaurants.pide` | Yeme & İçme > Restoranlar > Pide ve Lahmacun Salonları | pide salon, pide lahmacun, lahmacun, pide, börek, gözleme |
| `food.restaurants.pide.pideci` | Yeme & İçme > Restoranlar > Pide ve Lahmacun Salonları > Pideci | pideci, karadeniz pide |
| `food.restaurants.pide.lahmacuncu` | Yeme & İçme > Restoranlar > Pide ve Lahmacun Salonları > Lahmacuncu | lahmacuncu |
| `food.restaurants.pide.borekci` | Yeme & İçme > Restoranlar > Pide ve Lahmacun Salonları > Börekçi | börekçi, borekci, börek evi |
| `food.restaurants.lokanta` | Yeme & İçme > Restoranlar > Ev Yemekleri ve Lokantalar | ev yemekleri, ev yemek, esnaf lokanta, çorbacı, corbaci, işkembeci |
| `food.restaurants.lokanta.esnaf` | Yeme & İçme > Restoranlar > Ev Yemekleri ve Lokantalar > Esnaf Lokantası | esnaf lokanta, tabldot |
| `food.restaurants.lokanta.corbaci` | Yeme & İçme > Restoranlar > Ev Yemekleri ve Lokantalar > Çorbacı | çorbacı, corbaci, işkembeci, kelle paça |
| `food.cafe` | Yeme & İçme > Kafe ve Çay Mekanları | kafe, cafe, coffee, kahve, çay bahçe, çay evi |
| `food.cafe.cafes` | Yeme & İçme > Kafe ve Çay Mekanları > Kafeler | kafe, cafe, coffee, kahve, espresso, latte |
| `food.cafe.tea_gardens` | Yeme & İçme > Kafe ve Çay Mekanları > Çay Bahçeleri | çay bahçe, aile çay bahçe, çay evi, çay ocağı |
| `food.cafe.kiraathane` | Yeme & İçme > Kafe ve Çay Mekanları > Kıraathaneler | kıraathane, kiraathane, kahvehane |
| `food.bakery_dessert` | Yeme & İçme > Tatlı ve Pastaneler | pastane, pastahane, patisserie, tatlı, tatlıcı, baklava |
| `food.bakery_dessert.patisserie` | Yeme & İçme > Tatlı ve Pastaneler > Pastaneler | pastane, pastahane, patisserie, pasta, tatlıcı |
| `food.bakery_dessert.baklavaci` | Yeme & İçme > Tatlı ve Pastaneler > Baklavacı | baklavacı, baklava |
| `food.bakery_dessert.kunefeci` | Yeme & İçme > Tatlı ve Pastaneler > Künefeci | künefeci, künefe |
| `food.bakery_dessert.bakery` | Yeme & İçme > Tatlı ve Pastaneler > Fırınlar | fırın, firin, ekmek fırın, taş fırın, unlu mamul, simitçi |
| `culture` | Kültür | - |
| `culture.religious` | Kültür > Dini Mekanlar | dini mekan, ibadet, ibadethane |
| `culture.religious.islamic` | Kültür > Dini Mekanlar > İslami Mekanlar | külliye, medrese, imam hatip cami |
| `culture.religious.islamic.mosques` | Kültür > Dini Mekanlar > İslami Mekanlar > Camiler | cami, camii, camisi, mosque, ulu cami |
| `culture.religious.islamic.turbe` | Kültür > Dini Mekanlar > İslami Mekanlar > Türbeler | türbe, turbe, türbesi, tomb, tombs, mausoleum |
| `culture.religious.islamic.mescit` | Kültür > Dini Mekanlar > İslami Mekanlar > Mescitler | mescit, mescidi |
| `culture.religious.cemevleri` | Kültür > Dini Mekanlar > Cemevleri | cemevi, cem evi |
| `culture.religious.churches` | Kültür > Dini Mekanlar > Kiliseler | kilise, kilisesi, katedral, şapel, church |
| `culture.religious.synagogues` | Kültür > Dini Mekanlar > Sinagoglar | sinagog, havra, synagogue |
| `culture.heritage` | Kültür > Müzeler ve Tarihi Mekanlar | tarihi, anıt, anıtı, konak |
| `culture.heritage.museums` | Kültür > Müzeler ve Tarihi Mekanlar > Müzeler | müze, müzesi, museum |
| `culture.heritage.ancient_sites` | Kültür > Müzeler ve Tarihi Mekanlar > Antik Kentler ve Ören Yerleri | antik kent, ören yeri, örenyeri, höyük, tiyatrosu, amfitiyatro |
| `culture.heritage.castles` | Kültür > Müzeler ve Tarihi Mekanlar > Kaleler ve Saraylar | kale, kalesi, saray, sarayı, hisar, hisarı |
| `culture.arts` | Kültür > Sanat ve Gösteri Merkezleri | sanat merkezi, gösteri merkezi |
| `culture.arts.theaters` | Kültür > Sanat ve Gösteri Merkezleri > Tiyatrolar | tiyatro, tiyatrosu, sahne, sahnesi, opera |
| `culture.arts.cinemas` | Kültür > Sanat ve Gösteri Merkezleri > Sinemalar | sinema, cinema, sinemaları |
| `culture.arts.cultural_centers` | Kültür > Sanat ve Gösteri Merkezleri > Kültür Merkezleri | kültür merkez, gençlik merkez, kültür ve sanat |
| `culture.arts.libraries` | Kültür > Sanat ve Gösteri Merkezleri > Kütüphaneler | kütüphane, kütüphanesi, library |
| `health` | Sağlık | - |
| `health.hospitals` | Sağlık > Hastaneler | hastane, hastanesi, tıp merkezi, hospital |
| `health.hospitals.state` | Sağlık > Hastaneler > Devlet Hastaneleri | devlet hastane, şehir hastane, numune hastane |
| `health.hospitals.training` | Sağlık > Hastaneler > Eğitim ve Araştırma Hastaneleri | eğitim ve araştırma hastane, eğitim araştırma hastane, üniversite hastane, tıp fakültesi hastane |
| `health.hospitals.private` | Sağlık > Hastaneler > Özel Hastaneler | özel hastane, acıbadem, memorial, medical park, medicana |
| `health.clinics` | Sağlık > Poliklinikler ve Merkezler | poliklinik, polikliniği, sağlık merkezi, sağlık ocağı, sağlık hizmetleri, klinik |
| `health.clinics.dental` | Sağlık > Poliklinikler ve Merkezler > Ağız ve Diş Sağlığı Poliklinikleri | ağız ve diş, diş sağlığı, diş polikliniği, diş kliniği, diş hekimi, dental |
| `health.clinics.family_health` | Sağlık > Poliklinikler ve Merkezler > Aile Sağlığı Merkezleri | aile sağlığı merkez, sağlık ocağı, asm |
| `health.clinics.rehab` | Sağlık > Poliklinikler ve Merkezler > Rehabilitasyon Merkezleri | rehabilitasyon merkez, fizik tedavi, diyaliz merkez |
| `health.pharmacy_medical` | Sağlık > Eczaneler ve Medikal | medikal, ortopedi, ecza |
| `health.pharmacy_medical.pharmacies` | Sağlık > Eczaneler ve Medikal > Eczaneler | eczane, eczanesi, pharmacy, eczacı |
| `health.pharmacy_medical.optics` | Sağlık > Eczaneler ve Medikal > Optik ve Gözlükçüler | optik, gözlükçü, lens |
| `health.pharmacy_medical.vet` | Sağlık > Eczaneler ve Medikal > Veteriner Klinikleri | veteriner, pet klinik, hayvan hastane |
| `education` | Eğitim | - |
| `education.schools` | Eğitim > Okullar | okul, okulu, kolej, koleji, school |
| `education.schools.high_schools` | Eğitim > Okullar > Liseler | lise, lisesi, fen lise, high school |
| `education.schools.high_schools.anadolu` | Eğitim > Okullar > Liseler > Anadolu Liseleri | anadolu lise, anadolu lisesi |
| `education.schools.high_schools.vocational` | Eğitim > Okullar > Liseler > Mesleki ve Teknik Liseler | mesleki ve teknik, meslek lise, endüstri meslek, ticaret meslek, sağlık meslek |
| `education.schools.high_schools.imam_hatip` | Eğitim > Okullar > Liseler > İmam Hatip Liseleri | imam hatip lise, imam hatip |
| `education.schools.middle` | Eğitim > Okullar > Ortaokullar | ortaokul, ortaokulu |
| `education.schools.primary` | Eğitim > Okullar > İlkokullar | ilkokul, ilkokulu, ilköğretim |
| `education.schools.kindergarten` | Eğitim > Okullar > Anaokulları | anaokul, anaokulu, kreş, kreşi, gündüz bakım |
| `education.higher` | Eğitim > Yükseköğretim | yükseköğretim, kampüs, yerleşke |
| `education.higher.universities` | Eğitim > Yükseköğretim > Üniversiteler ve Fakülteler | üniversite, üniversitesi, fakülte, fakültesi, meslek yüksekokul, enstitü |
| `education.higher.dormitories` | Eğitim > Yükseköğretim > Öğrenci Yurtları | öğrenci yurt, öğrenci yurdu, kyk yurt, erkek öğrenci, kız öğrenci |
| `education.courses` | Eğitim > Kurslar | kurs, kursu, dershane, etüt merkez |
| `education.courses.driving` | Eğitim > Kurslar > Sürücü Kursları | sürücü kurs, sürücü kursu |
| `education.courses.language` | Eğitim > Kurslar > Dil ve Eğitim Kursları | dil kurs, ingilizce kurs, akademi, eğitim birimi, eğitim merkezi, kariyer merkezi |
| `lodging` | Konaklama | - |
| `lodging.hotels` | Konaklama > Oteller | otel, oteli, hotel, resort, apart otel, tatil köyü |
| `lodging.hotels.boutique` | Konaklama > Oteller > Butik Oteller | butik otel, boutique hotel |
| `lodging.hotels.thermal` | Konaklama > Oteller > Termal Oteller | termal otel, kaplıca, thermal |
| `lodging.pensions` | Konaklama > Pansiyonlar ve Konukevleri | pansiyon, pansiyonu, konukevi, misafirhane, öğretmenevi, apart |
| `lodging.residential` | Konaklama > Konut ve Siteler | sitesi, konutları, evleri, apartmanı, apartman, rezidans |
| `retail` | Alışveriş | - |
| `retail.grocery` | Alışveriş > Market ve Gıda | gıda, tekel, büfe, manav, manavı |
| `retail.grocery.supermarkets` | Alışveriş > Market ve Gıda > Süpermarketler | market, süpermarket, supermarket, migros, bim, a101 |
| `retail.grocery.bakkals` | Alışveriş > Market ve Gıda > Bakkallar | bakkal, bakkalı, bakkaliye |
| `retail.grocery.butchers` | Alışveriş > Market ve Gıda > Kasap ve Şarküteriler | kasap, kasabı, şarküteri, mandıra |
| `retail.grocery.nuts_herbs` | Alışveriş > Market ve Gıda > Kuruyemiş ve Aktarlar | kuruyemiş, aktar, baharat, kuruyemişçi, şekerleme |
| `retail.stores` | Alışveriş > Mağazalar | mağaza, mağazası, avm, alışveriş merkezi, spot |
| `retail.stores.clothing` | Alışveriş > Mağazalar > Giyim ve Tekstil | giyim, butik, boutique, tekstil, ayakkabı, terzi |
| `retail.stores.furniture` | Alışveriş > Mağazalar > Mobilya ve Halı | mobilya, halı, perde, züccaciye, ev tekstili |
| `retail.stores.jewelry` | Alışveriş > Mağazalar > Kuyumcular | kuyumcu, kuyumculuk, mücevher, sarraf, altın, saatçi |
| `retail.stores.stationery_books` | Alışveriş > Mağazalar > Kırtasiye ve Kitapçılar | kırtasiye, kitabevi, kitapçı, sahaf |
| `retail.stores.electronics` | Alışveriş > Mağazalar > Elektronik | elektronik, bilgisayar, telefon, bilişim, teknoloji, iletişim |
| `services` | Hizmetler | - |
| `services.personal_care` | Hizmetler > Kişisel Bakım | kişisel bakım, bakım salon |
| `services.personal_care.hair` | Hizmetler > Kişisel Bakım > Kuaförler ve Berberler | kuaför, kuaförü, berber, berberi, saç tasarım, coiffeur |
| `services.personal_care.hair.womens` | Hizmetler > Kişisel Bakım > Kuaförler ve Berberler > Kadın Kuaförleri | bayan kuaför, kadın kuaför |
| `services.personal_care.hair.mens` | Hizmetler > Kişisel Bakım > Kuaförler ve Berberler > Erkek Berberleri | erkek kuaför, erkek berber |
| `services.personal_care.beauty` | Hizmetler > Kişisel Bakım > Güzellik Salonları | güzellik salon, güzellik merkez, ağda salon, epilasyon, tırnak, estetik |
| `services.personal_care.hamam` | Hizmetler > Kişisel Bakım > Hamam ve Spa | hamam, hamamı, sauna, masaj salon, spa |
| `services.automotive` | Hizmetler > Otomotiv | otomotiv, oto galeri, galeri, motorsiklet |
| `services.automotive.repair` | Hizmetler > Otomotiv > Oto Servis ve Tamir | oto servis, oto tamir, oto elektrik, kaporta, ekspertiz, oto bakım |
| `services.automotive.rental` | Hizmetler > Otomotiv > Araç Kiralama (Rent a Car) | rent a car, oto kiralama, araç kiralama, car rental |
| `services.automotive.wash_tire` | Hizmetler > Otomotiv > Oto Yıkama ve Lastik | oto yıkama, oto lastik, lastik, car care, car wash |
| `services.automotive.fuel` | Hizmetler > Otomotiv > Akaryakıt İstasyonları | akaryakıt, benzin, petrol, opet, shell, petrol ofisi |
| `services.finance_legal` | Hizmetler > Finans ve Hukuk | finans, hukuk, avukat, mali müşavir, muhasebe, döviz |
| `services.finance_legal.banks` | Hizmetler > Finans ve Hukuk > Bankalar | banka, bankası, bank, atm |
| `services.finance_legal.banks.ziraat` | Hizmetler > Finans ve Hukuk > Bankalar > Ziraat Bankası | ziraat bankası, ziraat bankasi, t.c. ziraat bankası |
| `services.finance_legal.banks.isbank` | Hizmetler > Finans ve Hukuk > Bankalar > İş Bankası | iş bankası, is bankasi, türkiye iş bankası |
| `services.finance_legal.banks.halkbank` | Hizmetler > Finans ve Hukuk > Bankalar > Halkbank | halkbank, halk bankası |
| `services.finance_legal.banks.vakifbank` | Hizmetler > Finans ve Hukuk > Bankalar > Vakıfbank | vakıfbank, vakifbank, vakıflar bankası |
| `services.finance_legal.banks.garanti` | Hizmetler > Finans ve Hukuk > Bankalar > Garanti BBVA | garanti bankası, garanti bbva |
| `services.finance_legal.banks.akbank` | Hizmetler > Finans ve Hukuk > Bankalar > Akbank | akbank |
| `services.finance_legal.banks.yapikredi` | Hizmetler > Finans ve Hukuk > Bankalar > Yapı Kredi | yapı kredi, yapi kredi |
| `services.finance_legal.banks.other_banks` | Hizmetler > Finans ve Hukuk > Bankalar > Diğer Bankalar | kuveyt türk, türk ekonomi bankası, teb, anadolubank, denizbank, qnb |
| `services.finance_legal.notaries` | Hizmetler > Finans ve Hukuk > Noterler | noter, noteri, noterliği |
| `services.finance_legal.insurance` | Hizmetler > Finans ve Hukuk > Sigorta Acenteleri | sigorta, sigorta aracılık, acenteliği, allianz, axa sigorta |
| `services.finance_legal.real_estate` | Hizmetler > Finans ve Hukuk > Emlak Ofisleri | emlak, gayrimenkul, danışmanlık |
| `services.business` | Hizmetler > İş, İnşaat ve Sanayi | holding, grup, ticaret |
| `services.business.construction` | Hizmetler > İş, İnşaat ve Sanayi > İnşaat ve Yapı | inşaat, yapı, müteahhitlik, mimarlık, mühendislik, hafriyat |
| `services.business.logistics` | Hizmetler > İş, İnşaat ve Sanayi > Lojistik ve Nakliyat | lojistik, nakliyat, nakliye, taşımacılık, evden eve, depolama |
| `services.business.tourism` | Hizmetler > İş, İnşaat ve Sanayi > Turizm ve Seyahat Acenteleri | turizm, seyahat acentesi, travel, travel agency |
| `services.business.accounting` | Hizmetler > İş, İnşaat ve Sanayi > Mali Müşavirlik ve Danışmanlık | mali müşavirlik, muhasebe, bağımsız denetim, yeminli mali |
| `services.business.industrial` | Hizmetler > İş, İnşaat ve Sanayi > Sanayi ve Üretim | organize sanayi, sanayi sitesi, sanayi bölgesi, makina, makine, alüminyum |
| `services.agriculture` | Hizmetler > Tarım ve Hayvancılık | çiftliği, besi çiftliği, tarım, orman ürünleri, kooperatifi |
| `services.events` | Hizmetler > Etkinlik ve Toplantı Salonları | düğün salonu, konferans salonu, balo salonu, parti evi, sosyal tesisleri, sosyal tesis |
| `public` | Kamu ve Yerel Yönetim | - |
| `public.local_gov` | Kamu ve Yerel Yönetim > Yerel Yönetim | il özel idaresi |
| `public.local_gov.municipalities` | Kamu ve Yerel Yönetim > Yerel Yönetim > Belediyeler | belediye, belediyesi, büyükşehir belediye, zabıta |
| `public.local_gov.muhtarlik` | Kamu ve Yerel Yönetim > Yerel Yönetim > Muhtarlıklar | muhtarlık, muhtarlığı, muhtarı |
| `public.local_gov.governorate` | Kamu ve Yerel Yönetim > Yerel Yönetim > Kaymakamlık ve Valilikler | kaymakamlık, kaymakamlığı, valilik, valiliği, hükümet konağı, adliye |
| `public.services` | Kamu ve Yerel Yönetim > Kamu Hizmetleri | müdürlüğü |
| `public.services.post` | Kamu ve Yerel Yönetim > Kamu Hizmetleri > PTT ve Kargo | ptt, postane, kargo, yurtiçi kargo, aras kargo, mng kargo |
| `public.services.police` | Kamu ve Yerel Yönetim > Kamu Hizmetleri > Polis ve Güvenlik | polis, emniyet, karakol, jandarma, itfaiye |
| `public.services.associations` | Kamu ve Yerel Yönetim > Kamu Hizmetleri > Federasyon ve Dernekler | federasyon, federasyonu, dernek, derneği, vakıf, vakfı |
| `public.settlements` | Kamu ve Yerel Yönetim > Yerleşim ve Alanlar | - |
| `public.settlements.villages` | Kamu ve Yerel Yönetim > Yerleşim ve Alanlar > Köy ve Mahalleler | köyü, mahallesi, mah |
| `public.settlements.squares` | Kamu ve Yerel Yönetim > Yerleşim ve Alanlar > Meydanlar | meydanı, meydan |
| `public.settlements.cemeteries` | Kamu ve Yerel Yönetim > Yerleşim ve Alanlar > Mezarlıklar | mezarlığı, mezarlık, kabristan, şehitlik |
| `sports_outdoors` | Spor ve Açık Alan | - |
| `sports_outdoors.parks` | Spor ve Açık Alan > Parklar ve Rekreasyon | rekreasyon, sahil, yürüyüş parkuru |
| `sports_outdoors.parks.parks` | Spor ve Açık Alan > Parklar ve Rekreasyon > Parklar | park, parkı, millet bahçesi, botanik park |
| `sports_outdoors.parks.picnic` | Spor ve Açık Alan > Parklar ve Rekreasyon > Mesire Alanları | mesire, mesire alanı, piknik alanı, piknik yeri, tabiat park |
| `sports_outdoors.parks.amusement` | Spor ve Açık Alan > Parklar ve Rekreasyon > Lunaparklar | lunapark, aquapark, eğlence merkez |
| `sports_outdoors.facilities` | Spor ve Açık Alan > Spor Tesisleri | spor tesis, stadyum, stat, yüzme havuzu, havuz |
| `sports_outdoors.facilities.turf` | Spor ve Açık Alan > Spor Tesisleri > Halı Sahalar | halı saha, halısaha, futbol sahası |
| `sports_outdoors.facilities.gyms` | Spor ve Açık Alan > Spor Tesisleri > Spor Salonları ve Kulüpleri | spor salon, spor kulübü, fitness, pilates, gym, spor merkezi |
| `sports_outdoors.nature` | Spor ve Açık Alan > Doğal Alanlar ve Yer Şekilleri | - |
| `sports_outdoors.nature.landforms` | Spor ve Açık Alan > Doğal Alanlar ve Yer Şekilleri > Tepeler ve Yaylalar | tepesi, dağı, sırtı, yaylası, vadisi, kanyonu |
| `sports_outdoors.nature.beaches` | Spor ve Açık Alan > Doğal Alanlar ve Yer Şekilleri > Plajlar ve Sahil Kulüpleri | plaj, plajı, beach, beach club |
| `transport` | Ulaşım | - |
| `transport.hubs` | Ulaşım > İstasyon ve Duraklar | otogar, terminal, terminali |
| `transport.hubs.bus` | Ulaşım > İstasyon ve Duraklar > Otobüs ve Minibüs Durakları | durağı, durak, otobüs durağı, minibüs, dolmuş |
| `transport.hubs.rail` | Ulaşım > İstasyon ve Duraklar > Tren ve Metro İstasyonları | metro, tramvay, tren garı, tren istasyonu, metro istasyonu, marmaray |
| `transport.hubs.airports` | Ulaşım > İstasyon ve Duraklar > Havalimanları | havalimanı, havaalanı, airport |
| `transport.hubs.ports` | Ulaşım > İstasyon ve Duraklar > İskele ve Limanlar | iskele, iskelesi, liman, limanı, marina, feribot |
| `transport.hubs.taxi_parking` | Ulaşım > İstasyon ve Duraklar > Taksi ve Otoparklar | taksi, taksi durağı, otopark, otoparkı, parking |
| `transport.roads` | Ulaşım > Yollar, Caddeler ve Sokaklar | caddesi, cadde, sokak, sokağı, bulvarı, bulvar |
