# Generated dataset: example questions and answers (#22)

These examples come from the deterministic and annotation-based batch on dataset v0.2 (`data/generation/det-22`, 562 records, see [generation_deterministic.md](generation_deterministic.md)). The batch has up to two randomly picked records for each of the 15 tasks.

Each example shows:

- the catalogue's instruction seeds for the task;
- the record's parameters and source document;
- the input the model gets;
- the expected answer, rendered in the task's default representation.

The records do not contain the final student-facing wording yet. The instruction pools, identifier variants and training export are #24. Until then, the instruction seeds show what kind of question goes with each input. Not every seed fits every parameter setting; for example, "Dokonči větu" applies only to sentence gaps.

Only records whose sources all allow redistribution (Wikipedia, Wikisource, parliamentary transcripts, UD PUD) are shown. Records from non-commercial sources (UD PDT, FicTree), restricted sources (BUT-LCC, semANT) or sources with an unknown licence stay on internal storage. As a result, the morphology tasks have few examples here. Long inputs are cut with "…".

UD conventions carry through into the gold answers. For example, the perfective present form *pomůže* is annotated as present tense.

## `corr.diacritics_restore` – Doplnění diakritiky

Catalogue instruction seeds (final wording and variants come in #24):

- *Doplň do textu chybějící diakritiku.*
- *Text byl napsán bez háčků a čárek. Doplň je tam, kde patří, a nic jiného neměň – ani slovosled, ani interpunkci.*
- *Potřebuji tenhle text psaný bez diakritiky převést do normální podoby s háčky a čárkami.* (held out)

**Example 1** – source `wikipedia:146847` (2010+, encyclopedic), parameters `{"removal": "partial", "period": "contemporary"}`

Input:

```text
Jednou ze zajimavych metod etnometodologickeho vyzkumu je tzv. breaching. Spočívá v bourani rutin, narušuje bezne mechanismy komunikace a dává jim novy rozměr. V rámci teto metody Garfinkel pozadal své studenty, aby se po příchodu domu zacali chovat jako by byli hosté. Timto zasáhli do bezneho situačního schématu a přirozeně zpusobili značné znepokojení mezi rodiči. Toto naruseni umožňuje pochopit jiste mechanismy vystavby základních významů, na jejichž základě se clenove skupiny chovají, prestoze nebyly nikdy výslovně formulovány a byly prijaty zúčastněnými bez blizsi analýzy.
```

Expected answer (default rendering `corrected_text`):

```text
Jednou ze zajímavých metod etnometodologického výzkumu je tzv. breaching. Spočívá v bourání rutin, narušuje běžné mechanismy komunikace a dává jim nový rozměr. V rámci této metody Garfinkel požádal své studenty, aby se po příchodu domů začali chovat jako by byli hosté. Tímto zasáhli do běžného situačního schématu a přirozeně způsobili značné znepokojení mezi rodiči. Toto narušení umožňuje pochopit jisté mechanismy výstavby základních významů, na jejichž základě se členové skupiny chovají, přestože nebyly nikdy výslovně formulovány a byly přijaty zúčastněnými bez bližší analýzy.
```

**Example 2** – source `wikisource:Starosvětské písničky a jiné písně/Těm, kteří truchlí` (1900-1944, fiction), parameters `{"removal": "full", "period": "historical"}`

Input:

```text
Po listu list uz s vetvi spad’
a od hor tahne mrazny chlad
a klati vetve sem a tam. —
A ty's ze zustal v svete tom,
jak opusteny v poli strom
tak sam a sam?
```

Expected answer (default rendering `corrected_text`):

```text
Po listu list už s větví spad’
a od hor táhne mrazný chlad
a klátí větve sem a tam. —
A ty's že zůstal v světě tom,
jak opuštěný v poli strom
tak sám a sám?
```

## `corr.whitespace_hyphenation` – Oprava mezer, dělení slov a zalomení řádků

Catalogue instruction seeds (final wording and variants come in #24):

- *Spoj řádky do souvislých odstavců a odstraň dělení slov na koncích řádků. Skutečné spojovníky zachovej.*
- *Oprav chybějící a nadbytečné mezery mezi slovy. Nic jiného neměň.*
- *Text pochází z vícesloupcové sazby. Obnov souvislý text: odstraň rozdělení slov na konci řádků a sloučené nebo rozdělené výrazy oprav, ostatní ponech.* (held out)

**Example 1** – source `wikisource:Z ráje/Ctiboj kralevic` (1850-1899, nonfiction), parameters `{"operations": "word_boundaries", "keep_paragraphs": true}`

Input:

```text
Vyňal ze záňadří otcův popel, a políbiv jej pobožně, podal jej králové.

Svelikou slávou ukazovala nyní králová syna svého jásajícímuzástupu a vedla jej pak do zámku.

A když jí potom kralevic vypravoval, co a jak se událo, jak statečně si počínal, nemělo radování její konce.
```

Expected answer (default rendering `corrected_text`):

```text
Vyňal ze záňadří otcův popel, a políbiv jej pobožně, podal jej králové.

S velikou slávou ukazovala nyní králová syna svého jásajícímu zástupu a vedla jej pak do zámku.

A když jí potom kralevic vypravoval, co a jak se událo, jak statečně si počínal, nemělo radování její konce.
```

**Example 2** – source `wikisource:Proslov presidenta republiky ke školní mládeži` (1900-1944, nonfiction), parameters `{"operations": "all", "keep_paragraphs": true}`

Input:

```text
Zahájil jsem desítileté oslavy re-
publiky s legionáři a teď jste vy,
děti, druzí v řadě oslavovatelů.
Promluvme si tedy vážné slovíčko.

Přeju vám, jak jsem to slýchal od
malička, zdraví a boží požehnání.
Abyste byly a zůstaly dlouho
zdravé, musíte se o to přičinit; a
není to nic těžkého: pečujte o čs-
totu svého těla, nebojte se vody,
myjte se s chutí, koupejte se,
plavte, pohybujte se čile na čer-
stvém vzduchu a dejte se ohřávat
sluníčkem. Větrejte si světnici a
byt.
```

Expected answer (default rendering `corrected_text`):

```text
Zahájil jsem desítileté oslavy republiky s legionáři a teď jste vy, děti, druzí v řadě oslavovatelů. Promluvme si tedy vážné slovíčko.

Přeju vám, jak jsem to slýchal od malička, zdraví a boží požehnání. Abyste byly a zůstaly dlouho zdravé, musíte se o to přičinit; a není to nic těžkého: pečujte o čstotu svého těla, nebojte se vody, myjte se s chutí, koupejte se, plavte, pohybujte se čile na čerstvém vzduchu a dejte se ohřávat sluníčkem. Větrejte si světnici a byt.
```

## `corr.spelling_correct` – Oprava překlepů a pravopisu

Catalogue instruction seeds (final wording and variants come in #24):

- *Oprav pravopisné chyby a překlepy. Nic jiného neměň.*
- *Zkontroluj pravopis následujícího textu. Opravuj jen pravopis a překlepy, ne styl ani slovosled. Pokud je text v pořádku, napiš BEZ ZMĚN.*
- *Projdi text a oprav v něm překlepy a pravopisné chyby, aniž bys měnil cokoli dalšího.* (held out)

**Example 1** – source `wikipedia:1197162` (2010+, encyclopedic), parameters `{"error_types": "orthography", "n_errors": 4}`

Input:

```text
Reference

Externí odkazy 
 
 
 
 SFÚ
 SME.sk
 Litcentrum.sk
 Topky.sk

Slovenští scennáristé
Slovenští divadelní režiséři
Slovenští režiséři
Slovenští dokumentaristé
Držitelé Českého lva za nejlepší scénář
Absolventi Vysoké školi múzických umění v Bratislavě
Pedagogové na Vysoké škole múzických umění v Bratislavje
Držitelé ceny Slnko v sieti
Narození v roce 1949
Narozenní 26. září
Narození ve Vígľaši
Žijící lidé
Muži
```

Expected answer (default rendering `corrected_text`):

```text
Reference

Externí odkazy 
 
 
 
 SFÚ
 SME.sk
 Litcentrum.sk
 Topky.sk

Slovenští scenáristé
Slovenští divadelní režiséři
Slovenští režiséři
Slovenští dokumentaristé
Držitelé Českého lva za nejlepší scénář
Absolventi Vysoké školy múzických umění v Bratislavě
Pedagogové na Vysoké škole múzických umění v Bratislavě
Držitelé ceny Slnko v sieti
Narození v roce 1949
Narození 26. září
Narození ve Vígľaši
Žijící lidé
Muži
```

**Example 2** – source `wikipedia:1161133` (2010+, encyclopedic), parameters `{"error_types": "typos", "n_errors": 0}`

Input:

```text
Významní japanologové

Zahraniční 
 Ruth Benedictová (1887–1948), Američanka. kulturní antropoložka.
 John Harington Gubbins (1852–1929), Brit, konzul, spoluzakladatel Asijské společnosti pro Japonsko.
 Lafcadio Hearn (1850–1904), irsko-řecký spisovatel.
 Basil Hall Chamberlain (1850–1935), Brit, profesor na Tokijské císařské univerzitě.
 Donald Keene (1922–2019), americký pedagog, japanolog a překladatel.
 Hideo Levy (* 1950), japonsky píšící Američan a překladatel.
 Edwin O. Reischauer (1910–1990), Američan, diplomat.
 Ernest Mason Satow (1843–1929), Brit, diplomat, spoluzakladatel Asijské společnosti pro Japonsko.
 Edward Seidensticker (1921–2007), Američan, profesor a překladatel.
 Isaac Titsingh (1745–1812), Nizozemec, chirurg, kupec a diplomat, vedoucí činitel Nizozemské Východoindické společnosti.
 Svatý František Xaverský (1506–1552), navarrský katolický kněz a misionář.
```

Expected answer (default rendering `corrected_text`):

```text
Významní japanologové

Zahraniční 
 Ruth Benedictová (1887–1948), Američanka. kulturní antropoložka.
 John Harington Gubbins (1852–1929), Brit, konzul, spoluzakladatel Asijské společnosti pro Japonsko.
 Lafcadio Hearn (1850–1904), irsko-řecký spisovatel.
 Basil Hall Chamberlain (1850–1935), Brit, profesor na Tokijské císařské univerzitě.
 Donald Keene (1922–2019), americký pedagog, japanolog a překladatel.
 Hideo Levy (* 1950), japonsky píšící Američan a překladatel.
 Edwin O. Reischauer (1910–1990), Američan, diplomat.
 Ernest Mason Satow (1843–1929), Brit, diplomat, spoluzakladatel Asijské společnosti pro Japonsko.
 Edward Seidensticker (1921–2007), Američan, profesor a překladatel.
 Isaac Titsingh (1745–1812), Nizozemec, chirurg, kupec a diplomat, vedoucí činitel Nizozemské Východoindické společnosti.
 Svatý František Xaverský (1506–1552), navarrský katolický kněz a misionář.
```

## `corr.punctuation_restore` – Doplnění interpunkce

Catalogue instruction seeds (final wording and variants come in #24):

- *Doplň do textu interpunkci a velká písmena. Slova neměň.*
- *Do následujícího textu doplň pouze chybějící čárky podle pravidel českého pravopisu.*

**Example 1** – source `wikipedia:1045727` (2010+, encyclopedic), parameters `{"scope": "punctuation_and_case"}`

Input:

```text
po ukončení 2 světové války byla obnovena civilní výroba traktorů typem с-80 сталинец-80 stalinec-80 z roku 1946 v roce 1958 se podnik vrátil k původnímu názvu čeljabinský traktorový závod roku 1961 vstoupil do výroby traktor s dieselelektrickým pohonem typ det-250 дэт-250 miliontý traktor z čtz byl vyroben v roce 1984 v roce 1990 vznikl traktor s hydromechanickým přenosem výkonu model t-10
```

Expected answer (default rendering `corrected_text`):

```text
Po ukončení 2. světové války byla obnovena civilní výroba traktorů typem С-80 (Сталинец-80, Stalinec-80) z roku 1946. V roce 1958 se podnik vrátil k původnímu názvu Čeljabinský traktorový závod. Roku 1961 vstoupil do výroby traktor s dieselelektrickým pohonem – typ DET-250 (ДЭТ-250). Miliontý traktor z ČTZ byl vyroben v roce 1984. V roce 1990 vznikl traktor s hydromechanickým přenosem výkonu (model T-10).
```

**Example 2** – source `wikipedia:1873229` (2010+, encyclopedic), parameters `{"scope": "punctuation_and_case"}`

Input:

```text
životopis 
jan kolací studoval v praze na národohospodářské fakultě vysoké škole ekonomické vše a bankovním institutu české soukromé vysoké škole neuniverzitního typu od roku 1995 byl manažerem v investiční a poštovní bance ipb české konsolidační agentuře a holdingu ppf petra kellnera byl členem vedení holdingu tv prima fotbalového stadionu eden arena v praze-vršovicích pražského hotelu panorama hotelu intercontinental a karlovarského porcelánu od 1 července 2023 je provozní ředitel coo investiční společnosti kaprain holdings kde působí od založení společnosti v roce 2013 karlem pražákem a kde se podílel na strukturovaném financování plánování řízení cashflow a vedení firem holdingu karel pražák uvedl honza kolací je s námi od samotného počátku a jsem přesvědčený že přispěje k co nejefektivnějšímu fungování a růstu celé skupiny jan kolací je členem dozorčí rady společnosti ab credit a s
```

Expected answer (default rendering `corrected_text`):

```text
Životopis 
Jan Kolací studoval v Praze na národohospodářské fakultě Vysoké škole ekonomické (VŠE) a Bankovním institutu – české soukromé vysoké škole neuniverzitního typu. Od roku 1995 byl manažerem v Investiční a Poštovní bance (IPB), České konsolidační agentuře a holdingu PPF Petra Kellnera. Byl členem vedení holdingu TV Prima, fotbalového stadionu Eden Arena v Praze-Vršovicích, pražského hotelu Panorama, hotelu Intercontinental a Karlovarského porcelánu. Od 1. července 2023 je provozní ředitel (; COO) investiční společnosti Kaprain Holdings, kde působí od založení společnosti v roce 2013 Karlem Pražákem a kde se podílel na strukturovaném financování, plánování, řízení cashflow a vedení firem holdingu. Karel Pražák uvedl: „Honza Kolací je s námi od samotného počátku a jsem přesvědčený, že přispěje k co nejefektivnějšímu fungování a růstu celé skupiny.“ Jan Kolací je členem dozorčí rady společnosti AB - CREDIT a. s.
```

## `corr.ocr_correct` – Oprava chyb OCR

Catalogue instruction seeds (final wording and variants come in #24):

- *Oprav pouze chyby OCR. Zachovej dobový pravopis, interpunkci a členění textu.*
- *Následující text vznikl automatickým rozpoznáním tištěné předlohy a obsahuje chyby rozpoznávání. Oprav jen tyto chyby. Dobový pravopis ani chyby původního tisku neopravuj a zachovej konce řádků.*
- *Najdi v textu slova poškozená při rozpoznávání (OCR) a oprav je. Pravopis neopravuj ani nemodernizuj.* (held out)

**Example 1** – source `wikisource:Válka z roku 1866 v Čechách, její vznik, děje a následky/V. Operace prince Bedřicha Karla a generála Herwartha` (1850-1899, nonfiction), parameters `{"keep_line_breaks": true, "noise_level": "light", "input_kind": "synthetic"}`

Input:

```text
Ztráty rakouského vojska udává zpráva generálního štábu takto: mrtvých 106, raněných 247, pohřešených 140, zajatých 555.

Vítězná biva u Podolí byla pro Prusy výtečným začátkem války. Oni seznali velkou převahu svojí střelné zbraně nad zbraní rakouskou a překonali do jísté míry svuj počáteční velký strach před udatností rakouského vojska. Ale proto přece nedovolil opatrný princ Bedřich, aby nepřítel stihán byl a rychle ku předu dále se postoupilo; on nechal celý následující den — 27. červen — minouti, aniž k Jičinu se přiblížil aneb na Clam Gallasa, udeřil. Dne toho ppouzil ku přípravě na oba dni následující a dal za tím účelem prrovésti jenom nek0lik krátkých pohybů. Poslal osmou divisi 4. sboru (Franseckého) a celý 3. sor armádníí do’ Turnova, 2. pak armádní sbor do Podolí, kdež sse tento s Horovou divisi spojil.
```

Expected answer (default rendering `corrected_text`):

```text
Ztráty rakouského vojska udává zpráva generálního štábu takto: mrtvých 106, raněných 247, pohřešených 140, zajatých 555.

Vítězná bitva u Podolí byla pro Prusy výtečným začátkem války. Oni seznali velkou převahu svojí střelné zbraně nad zbraní rakouskou a překonali do jisté míry svůj počáteční velký strach před udatností rakouského vojska. Ale proto přece nedovolil opatrný princ Bedřich, aby nepřítel stíhán byl a rychle ku předu dále se postoupilo; on nechal celý následující den — 27. červen — minouti, aniž k Jičínu se přiblížil aneb na Clam Gallasa udeřil. Dne toho použil ku přípravě na oba dni následující a dal za tím účelem provésti jenom několik krátkých pohybů. Poslal osmou divisi 4. sboru (Franseckého) a celý 3. sbor armádní do Turnova, 2. pak armádní sbor do Podolí, kdež se tento s Hornovou divisi spojil.
```

**Example 2** – source `wikisource:Na domácí půdě/Koledníci` (1850-1899, fiction), parameters `{"keep_line_breaks": true, "noise_level": "light", "input_kind": "synthetic"}`

Input:

```text
Ty, lhostejně jenž se ubiráš kol,
     což neslyšíš — píseň to česka,
v ní starý ten dávný, utkvělý bol
     zněl před věky jako zní dneska.

Ne koledníků ubohá tvář,
     to české slovo tě prosí
a z něho se line btlémská zář,
     ž lzou oko se rosí!
```

Expected answer (default rendering `corrected_text`):

```text
Ty, lhostejně jenž se ubíráš kol,
     což neslyšíš — píseň to česká,
v ní starý ten dávný, utkvělý bol
     zněl před věky jako zní dneska.

Ne koledníků ubohá tvář,
     to české slovo tě prosí
a z něho se line betlémská zář,
     až slzou oko se rosí!
```

## `corr.ocr_flag` – Označení podezřelých míst OCR

Catalogue instruction seeds (final wording and variants come in #24):

- *Označ v textu slova, která jsou pravděpodobně chybně rozpoznána (OCR). Nic neopravuj, jen je obal značkami <chyba></chyba>.*
- *Kde v tomto přepisu skenu jsou chyby rozpoznávání? Vrať text beze změn s vyznačenými podezřelými slovy.*

**Example 1** – source `wikisource:Slezské báje a pověsti národní/Čarodějnice` (1850-1899, fiction), parameters `{"granularity": "word"}`

Input:

```text
V zákoně od císaře Josefa I. vydaném stojí mi'mo jiné: „Pro skutečné caroděství, které by buď patrným neb tajným závazkem a ma jící se zlým duchem smlúvú se stalo a tím lidem, hovadům, na oseníchh zemských, vinohrade ch, zahradách, štěpnicích se škoda činila, náleží pokuta ohně, ačkoliv tato zlehčena může býti stětím a teprve těla spálcním.“
```

Expected answer (default rendering `flagged_spans`):

```text
V zákoně od císaře Josefa I. vydaném stojí <chyba>mi'mo</chyba> jiné: „Pro skutečné <chyba>caroděství,</chyba> které by buď patrným neb tajným závazkem a <chyba>ma jící</chyba> se zlým duchem smlúvú se stalo a tím lidem, hovadům, na <chyba>oseníchh</chyba> zemských, <chyba>vinohrade ch,</chyba> zahradách, štěpnicích se škoda činila, náleží pokuta ohně, ačkoliv tato zlehčena může býti stětím a teprve těla <chyba>spálcním.“</chyba>
```

**Example 2** – source `wikisource:Pohádky špatně končící/Šperky` (1850-1899, fiction), parameters `{"granularity": "word"}`

Input:

```text
Ne’mmůžete tusiti ten strašlivý pocit, jaký e tu človvěka zmocňuje. Není to žal — ale je to hanba, st'rašlivý sud, pokorení — když vaše firma, to poctivé jméno, ode dávna slavě pověstné, náhe seřti, strhávajíc pá de m svým i jiné. Tu propadáte straslivé zoufalosti — a zase věříte každému klamnému úsměvu naděje.
```

Expected answer (default rendering `flagged_spans`):

```text
<chyba>Ne’mmůžete</chyba> <chyba>tusiti</chyba> ten strašlivý pocit, jaký <chyba>e</chyba> tu <chyba>človvěka</chyba> zmocňuje. Není to žal — ale je to hanba, <chyba>st'rašlivý</chyba> <chyba>sud,</chyba> <chyba>pokorení</chyba> — když vaše firma, to poctivé jméno, ode dávna <chyba>slavě pověstné, náhe seřti,</chyba> strhávajíc <chyba>pá de m</chyba> svým i jiné. Tu propadáte <chyba>straslivé</chyba> zoufalosti — a zase věříte každému klamnému úsměvu naděje.
```

## `seg.reorder` – Obnovení pořadí přeházených vět a odstavců

Catalogue instruction seeds (final wording and variants come in #24):

- *Věty jsou přeházené. Urči jejich správné pořadí.*
- *Následující úseky pocházejí z jednoho textu, ale jsou v náhodném pořadí. Seřaď je tak, aby text dával smysl a navazoval. Znění úseků neměň.*
- *Odstavce tohoto zápisu se při kopírování pomíchaly. Dej je, prosím, zpátky do původního pořadí.* (held out)

**Example 1** – source `wikipedia:844439` (2010+, encyclopedic), parameters `{"unit": "sentence", "n_items": 4, "id_style": "letters", "anchor_first": false}`

Input:

```json
{
 "items": {
  "k71b52c": "Původní ruční výšivka (známá od 16. století ve východní Evropě) se asi od konce 19. století zhotovuje na  člunkovém vyšívacím stroji  knoflíkovým stehem.",
  "k3c5279": "Tkaniny s eyeletovou výšivkou se používají na halenky, letní šaty, sukně aj.",
  "k49f621": "Eyelet se obvykle vyšívá na lehké tkanině z bavlny, směsi polyester/ bavlna nebo lnu.",
  "k37c4fc": "Tkanina se z vnitřní části vyšitých tvarů (nejčastěji kroužků) potom odstraňuje vystřihováním nebo vysekáváním."
 }
}
```

Expected answer (default rendering `id_sequence`):

```text
k49f621, k71b52c, k37c4fc, k3c5279
```

**Example 2** – source `wikisource:Větévky z útlého kmene/Prsten` (1850-1899, fiction), parameters `{"unit": "paragraph", "n_items": 7, "id_style": "letters", "anchor_first": false}`

Input:

```json
{
 "items": {
  "k8baee6": "Hrabě Světelský překročil práh salonu a chtěl proniknouti mořem plamenů. Však v okamžiku vzplanul na něm noční oblek. Zoufale naříkaje, byl nucen odstoupiti.",
  "k460439": "V saloně před dětským pokojem šlehaly plameny až ke stropu. Nejvíce zuřil požár v okolí silných dubových dveří, za nimiž dlel hraběcí synáček se svou vychovatelkou.",
  "kadc3c7": "Starý komorník sepjal ruce a ohlížel se po svém vnukovi. Však toho zde nebylo. Již před chvílí byl odběhl do dvora, kamž vedlo okno dětského pokoje. Chvatně uchopil dlouhý řebřík, ležící u zdi a vztýčil jej právě pod oknem. Jako veverka vyšplhal se vzhůru. Ale, jak se zděsil, shledav, že řebřík nedosahuje k oknu. Jal se tedy křičeti na vychovatelku, aby otevřela okno a aby mu podala mladého hraběte. Však jeho hlas zanikl v praskotu ohně. Rychle sjel do dvora. Přiskočil ke studni, polil se řádně vodou a hlavu obalil namočenou plachtou, již strhl s nedalekého povozu. Jako šipka pak doběhl k salonu.",
  "k3b39d3": "Hrabě chytil se za hlavu. „Pro Bůh, mé dítě!“ vzkřikl hrozně. A jako šílenec řítil se do pokojů. Sluhové a Václav za ním. Proběhli řadu komnat, kdež pro čpavý a hustý dým viděli jen nezřetelně. Dostali se až k dětskému pokoji. Zjevilo se jim hrůzné divadlo.",
  "k9afced": "Tu ozval se uvnitř pokojů hrozný křik. Zřetelně bylo slyšeti ženský hlas a dětský pláč.",
  "k564f69": "Však nikdo se nehnu …
```

Expected answer (default rendering `id_sequence`):

```text
k9afced, k3b39d3, k460439, k8baee6, k4d6140, k564f69, kadc3c7
```

## `seg.split` – Rozdělení textu na věty a odstavce

Catalogue instruction seeds (final wording and variants come in #24):

- *Rozděl text na jednotlivé věty. Znění textu neměň.*
- *Text ztratil původní členění na odstavce. Urči, kde začínají jednotlivé odstavce, a text jimi rozděl. Slova, interpunkci ani jejich pořadí neměň.*
- *Potřebuju tenhle přepis rozsekat po větách, ale pozor na zkratky a data, za kterými věta nekončí.*

**Example 1** – source `wikipedia:521896` (2010+, encyclopedic), parameters `{"unit": "paragraph", "input_layout": "single_line"}`

Input:

```text
Přínos pro města posílení dobrého jména u občanů i partnerů (obraz společensky odpovědného, následováníhodného trendy města) český příklad (možnost získat mezi prvními prestižní status a být svým etickým nákupním chováním vzorem pro další instituce a jednotlivé spotřebitele v ČR) zisk mediální pozornosti odpovědné zacházení s veřejnými prostředky, positivní využití kupní síly veřejných institucí (přidaná sociální hodnota je zárukou vysokého zhodnocení vynaložených prostředků), stimulace trhu poptávkou po sociálně odpovědných produktech (větší dostupnost, nižší cena), podpora rodin drobných producentů v rozvojových zemích, systémové řešení nucené dětské práce, ničení životního prostředí a chudoby. Odkazy Reference Externí odkazy Fairtradová města Fairtrade Česko a Slovensko NaZemi Fair point (kampaň za odpovědné nákupy veřejných institucí) Fairtrade Towns
```

Expected answer (default rendering `line_per_segment`):

```text
Přínos pro města posílení dobrého jména u občanů i partnerů (obraz společensky odpovědného, následováníhodného trendy města) český příklad (možnost získat mezi prvními prestižní status a být svým etickým nákupním chováním vzorem pro další instituce a jednotlivé spotřebitele v ČR) zisk mediální pozornosti odpovědné zacházení s veřejnými prostředky, positivní využití kupní síly veřejných institucí (přidaná sociální hodnota je zárukou vysokého zhodnocení vynaložených prostředků), stimulace trhu poptávkou po sociálně odpovědných produktech (větší dostupnost, nižší cena), podpora rodin drobných producentů v rozvojových zemích, systémové řešení nucené dětské práce, ničení životního prostředí a chudoby.
Odkazy
Reference
Externí odkazy
Fairtradová města Fairtrade Česko a Slovensko NaZemi Fair point (kampaň za odpovědné nákupy veřejných institucí) Fairtrade Towns
```

**Example 2** – source `wikipedia:610463` (2010+, encyclopedic), parameters `{"unit": "paragraph", "input_layout": "single_line"}`

Input:

```text
Charakteristka Pod kariérové poradenství zahrnujeme individuální nebo skupinové poradenství zaměřené na volbu vzdělávací a profesní dráhy, na volbu prvního zaměstnání, na změnu zaměstnání, na další vzdělávání (vzdělávání dospělých, celoživotní učení), na návrat do pracovního procesu, případně i na změnu původní kvalifikace a původního povolání. Služby kariérového poradenství jsou poskytovány různými organizacemi a jednotlivci, jak v rezortu školství (výchovní poradci, pedagogicko-psychologické poradny, vysokoškolské poradny, školní psychologové), tak v rezortu práce a sociálních věcí (úřady práce), tak v soukromé sféře (personální agentury, soukromé zprostředkovatelny práce, centra bilanční diagnostiky). Klíčové pro kariérové poradenství jsou kariérové informace, veřejně dostupné v různých specializovaných informačních systémech a databázích. Externí odkazy Služby zaměstnanosti – Portál  …
```

Expected answer (default rendering `line_per_segment`):

```text
Charakteristka Pod kariérové poradenství zahrnujeme individuální nebo skupinové poradenství zaměřené na volbu vzdělávací a profesní dráhy, na volbu prvního zaměstnání, na změnu zaměstnání, na další vzdělávání (vzdělávání dospělých, celoživotní učení), na návrat do pracovního procesu, případně i na změnu původní kvalifikace a původního povolání.
Služby kariérového poradenství jsou poskytovány různými organizacemi a jednotlivci, jak v rezortu školství (výchovní poradci, pedagogicko-psychologické poradny, vysokoškolské poradny, školní psychologové), tak v rezortu práce a sociálních věcí (úřady práce), tak v soukromé sféře (personální agentury, soukromé zprostředkovatelny práce, centra bilanční diagnostiky).
Klíčové pro kariérové poradenství jsou kariérové informace, veřejně dostupné v různých specializovaných informačních systémech a databázích.
Externí odkazy Služby zaměstnanosti – Portál Ministerstva práce a sociálních věcí Národní soustava povolání – Katalog povolání na českém trhu práce Centrální databáze kompetencí – Komplexní databáze kompetencí (měkké, obecné, odborné) Infabsolvent – Důležité kariérové informace pro mládež při volbě školního vzdělání Neflákám se – Důležité kariérové informace pro dospělé Integrovaný systém typových pozic – Komplexní informace o světě práce Národní soustava kvalifikací – Soustava kvalifikací ČR podle zákona č. 179/2006 Sb. eKariéra – Interne …
```

## `seg.intruder` – Nalezení úseku, který do textu nepatří

Catalogue instruction seeds (final wording and variants come in #24):

- *Najdi větu, která do textu nepatří, a odpověz jejím identifikátorem. Pokud tam taková věta není, napiš „Žádný“.*
- *Najdi úsek, který byl do textu vložen odjinud a s ostatními nesouvisí.*

**Example 1** – source `wikipedia:109819` (2010+, encyclopedic), parameters `{"unit": "sentence", "difficulty": "easy", "may_be_none": true}`

Input:

```json
{
 "items": {
  "kc288c8": "Okraj katastru protíná dálnice D3 Nová Hospoda 2 Tábor a silnice II/603 Nová Hospoda 2 Sudoměřice u Tábora – Tábor.",
  "kf9ad54": "Železnice – Obec protíná železniční trať 220 (Praha –) Benešov u Prahy – Tábor – České Budějovice.",
  "k7b4ba2": "Je to jednokolejná elektrizovaná celostátní trať zařazená do evropského železničního systému, součást 4. koridoru.",
  "k1f500c": "Doprava byla zahájena roku 1871."
 }
}
```

Expected answer (default rendering `ids`):

```text
Žádný
```

**Example 2** – source `wikisource:Sv. Prokop, opat a ochránce český` (1900-1944, nonfiction), parameters `{"unit": "sentence", "difficulty": "easy", "may_be_none": false}`

Input:

```json
{
 "items": {
  "k5c8134": "Po tři dny se připravoval zbožně na smrt.",
  "ka4280e": "Třetího dne, mezi tím co mniši konali obvyklé bohoslužby v chrámě, modlil se nemocný opat na lůžku kněžské hodinky.",
  "k1c0b6f": "Je to bankrot kolektivismu, ale také karikatura individualismu.",
  "kbc78cf": "Navečer konče svou pobožnost, upadl pojednou do mdlob.",
  "k29c357": "V zápětí přišli k němu všichni řeholní bratři.",
  "k319fef": "Opat slovy srdečnými a dojímavými se s nimi loučil, posiluje je útěchou a napomínaje je ke svornosti a stálosti v dobrém."
 }
}
```

Expected answer (default rendering `ids`):

```text
k1c0b6f
```

## `seg.insertion_point` – Určení místa vynechané věty

Catalogue instruction seeds (final wording and variants come in #24):

- *Z textu byla vynechána uvedená věta. Na které z označených míst [1], [2], … patří? Odpověz pouze číslem místa.*
- *Kam do textu patří tato vynechaná věta?*

**Example 1** – source `wikisource:Sichat Jicchak/Žalm 90` (1900-1944, nonfiction), parameters `{"unit": "sentence", "may_be_none": false}`

Input:

```json
{
 "text": "[1] Z rána kvete a pomíjí, u večer se poseče a usychá. [2] Neboť hyneme od hněvu Tvého, a prchlivostí Tvou jsme ustrašeni. [3] Nebo všichni dnové naši minou prchlivostí Tvou; končíme léta svá jako pomyšlení. [4] Dnů života našeho — těch jest sedmdesát let, a jest-li kdo při síle, osmdesát let, a pýcha jejich jest obtíž a bída; nebo mine rychle a zaletíme. [5] Kdo zná sílu hněvu Tvého, aby se Tě bál dle prchlivosti Tvé? [6] Počítati dnů našich tedy nauč nás, abychom získali srdce moudré. [7] Navrať se, Hospodine! — jak dlouho ještě? — a slituj se nad služebníky Svými. [8]",
 "sentence": "Ty stavíš provinění naše před Sebe, a tajnosti naše na světlo obličeje Svého."
}
```

Expected answer (default rendering `ids`):

```text
3
```

**Example 2** – source `wikipedia:586170` (2010+, encyclopedic), parameters `{"unit": "sentence", "may_be_none": false}`

Input:

```json
{
 "text": "[1] He 176 byl poháněný novými motory Walter. [2] Jednalo se o malé, jednoduché letadlo, postavené skoro celé ze dřeva, s odkrytým kokpitem. [3] Pilot měl svou váhou přenést těžiště více dopředu, protože prázdné letadlo tahalo ocas po zemi. [4]",
 "sentence": "Mělo konvenční podvozek s třemi koly."
}
```

Expected answer (default rendering `ids`):

```text
3
```

## `gen.infill` – Doplnění vynechaného textu

Catalogue instruction seeds (final wording and variants come in #24):

- *Doplň do textu chybějící výraz místo značky [DOPLŇ]. Vypiš jen doplněný výraz.*
- *V textu chybí jedna věta. Napiš ji tak, aby navazovala na okolní text obsahem i stylem.*
- *Dokonči větu.*

**Example 1** – source `wikipedia:177178` (2010+, encyclopedic), parameters `{"gap_unit": "word", "n_gaps": 3, "output_scope": "full_text"}`

Input:

```text
Pravidla klasifikace 
Pravidla klasifikace se řídí podle Mezinárodního kódu fytocenologické nomenklatury. Klasifikační jednotka kterékoliv úrovně se ve fytocenologii nazývá [DOPLŇ 1] (v taxonomii biologických druhů se v obdobném významu používá slovo taxon). Taxonomická kategorie se ve [DOPLŇ 2] nazývá rank. Jména syntaxonů se obvykle tvoří z názvu botanického druhu (nebo názvů dvou [DOPLŇ 3] oddělených spojovníkem), doplněného koncovkou příslušné úrovně kategorizace (příslušného ranku). Za název se přidává zkratka autorské citace, tedy údaj o tom, kdo syntaxon zavedl. Je zvykem zapisovat (i u běžných citacích v článku) nejen autora, ale i rok.
```

Expected answer (default rendering `plain`):

```text
Pravidla klasifikace 
Pravidla klasifikace se řídí podle Mezinárodního kódu fytocenologické nomenklatury. Klasifikační jednotka kterékoliv úrovně se ve fytocenologii nazývá syntaxon (v taxonomii biologických druhů se v obdobném významu používá slovo taxon). Taxonomická kategorie se ve fytocenologii nazývá rank. Jména syntaxonů se obvykle tvoří z názvu botanického druhu (nebo názvů dvou druhů oddělených spojovníkem), doplněného koncovkou příslušné úrovně kategorizace (příslušného ranku). Za název se přidává zkratka autorské citace, tedy údaj o tom, kdo syntaxon zavedl. Je zvykem zapisovat (i u běžných citacích v článku) nejen autora, ale i rok.
```

**Example 2** – source `wikisource:Karel Havlíček Borovský (Tůma)/XXXIII. Za zlatou svobodu` (1850-1899, nonfiction), parameters `{"gap_unit": "word", "n_gaps": 1, "output_scope": "gap_only"}`

Input:

```text
K soudům ale bude též každý Čech jen české spisy podávati, zvláště od té doby, co víme, že se u všech soudů vyšších jen německy jedná. Mám ku př. soud o několik tisíc a vím, že písemnosti mé české jenom pan referent čísti bude a že tedy, kdyby jim také pan referent dobře rozuměl, přece jen budu odevzdán do jeho milosti, že by však, kdyby písemnosti mé německé byly, celé kollegium soudců je slyšeti a nade mnou rozhodovati mohlo. „Vídeňský Denník“ nepochybně myslí, že všichni [DOPLŇ] jsou tak nezištní a obětovní pro národ a vlast, jako on sám, že též všichni čeští občané jsou vždy hotovi obětovati jmění, život, ba i více svému přesvědčení, jako to mužové „Víd. Den.“ učinili a každodenně činí: a proto od nás žádá tak velikou obětovnost, abychom raději prohrání procesů svých snesli, než bychom německé spisy k soudům podávali. My však, ačkoli velkou úctu máme k obecenstvu, nepředstavujeme si  …
```

Expected answer (default rendering `plain`):

```text
občané
```

## `cls.period_estimate` – Odhad doby vzniku textu

Catalogue instruction seeds (final wording and variants come in #24):

- *Odhadni, z jakého období text pochází. Vyber jednu z možností: {label_set}.*
- *Podle jazyka, pravopisu a obsahu urči, kdy text pravděpodobně vznikl. Letopočty jsou v textu skryté. Odpověz jen názvem období.*
- *Mám tenhle útržek bez data. Dokážeš z jazyka odhadnout, ze které doby asi je? Vyber z: {label_set}.* (held out)

**Example 1** – source `wikipedia:1558148` (2010+, encyclopedic), parameters `{"granularity": "period", "years_masked": true}`

Input:

```json
{
 "text": "Roku [rok] bylo plavidlo převedeno do rezervy. V letech [rok]–[rok] bylo plavidlo reaktivováno jako transportní a mimo jiné se podílelo na stavbě radarových stanic ve východní Kanadě a Grónsku. Roku [rok] bylo plavidlo reaktivováno a dne 1. května [rok] zařazeno řeckým námořnictvem jako Syros (L-144). Vyřazeno bylo roku [rok].",
 "label_set": "před rokem 1800, 1800–1849, 1850–1899, 1900–1944, 1945–1989, 1990–2009, od roku 2010"
}
```

Expected answer (default rendering `label_only`):

```text
od roku 2010
```

**Example 2** – source `psp:1993ps/stenprot/029schuz/s029031` (1990-2009, administrative), parameters `{"granularity": "period", "years_masked": true}`

Input:

```json
{
 "text": "Předseda PSP Milan Uhde: 127. hlasování\nse týká posledního pozměňovacího\nnávrhu, jehož autorkou je paní poslankyně\nEva Nováková. Kdo podporujete tento návrh,\nstiskněte tlačítko a zvedněte ruku.\nKdo je proti? Kdo se zdržel hlasování?",
 "label_set": "před rokem 1800, 1800–1849, 1850–1899, 1900–1944, 1945–1989, 1990–2009, od roku 2010"
}
```

Expected answer (default rendering `label_only`):

```text
1990–2009
```

## `morph.lemmatize` – Lematizace

Catalogue instruction seeds (final wording and variants come in #24):

- *Převeď všechna slova v textu na základní tvar.*
- *Ke každému z uvedených slov napiš jeho základní (slovníkový) tvar tak, jak by bylo uvedeno ve slovníku. Řiď se významem slova ve větě.*
- *Lematizuj text: u podstatných jmen uveď 1. pád jednotného čísla, u sloves infinitiv, u přídavných jmen 1. pád jednotného čísla mužského rodu v 1. stupni.*
- *Jaký je slovníkový tvar slov, která jsou v textu níže vyjmenovaná?* (held out)

**Example 1** – source `ud:PUD/w05003` (2010+, news), parameters `{"mode": "selected", "lemma_convention": "ud", "period": "contemporary", "n_selected": 1}`

Input:

```json
{
 "text": "Pod jeho správou směly volit ženy, byly legalizovány politické strany, směli se vrátit všichni vyhnanci a byli osvobozeni zbývající političtí vězni. Zhroucení a intervence desítek bank vedly k úniku kapitálu, což způsobilo, že firmy bankrotovaly.",
 "words": [
  "firmy"
 ]
}
```

Expected answer (default rendering `lemmatized_text`):

```text
pod jeho správa smět volit žena, být legalizovaný politický strana, smět se vrátit všechen vyhnanec a být osvobozený zbývající politický vězeň. zhroucení a intervence desítka banka vést k únik kapitál, což způsobit, že firma bankrotovat.
```

**Example 2** – source `ud:PUD/w03010` (2010+, news), parameters `{"mode": "selected", "lemma_convention": "ud", "period": "contemporary", "n_selected": 2}`

Input:

```json
{
 "text": "Na jaře 1948 napsal belgický umělec v naději na filmovou adaptaci Tintina dopis Waltu Disneyovi a marně žádal o jeho podporu. V létě se Georg a jeho manželka vrátili do Švýcarska v doprovodu 18leté Rosany, která byla dcerou jednoho z Germaininých přátel. Během dovolené, jak krátce poté připustil, si začal mimomanželský poměr s mladou dívkou.",
 "words": [
  "Rosany",
  "přátel"
 ]
}
```

Expected answer (default rendering `lemmatized_text`):

```text
na jaro 1948 napsat belgický umělec v naděje na filmový adaptace Tintin dopis Walt Disney a marně žádat o jeho podpora. v léto se Georg a jeho manželka vrátit do Švýcarsko v doprovod 18letý Rosana, který být dcera jeden z Germainin přítel. během dovolená, jak krátce poté připustit, se začít mimomanželský poměr s mladý dívka.
```

## `morph.pos_tag` – Určení slovních druhů

Catalogue instruction seeds (final wording and variants come in #24):

- *Urči slovní druh každého slova ve větě.*
- *Ke každému slovu ve větě připiš za lomítko jeho slovní druh jako značku UD (NOUN, VERB, ADJ …). Interpunkci vynech.*
- *Jakým slovním druhem je ve větě uvedené slovo? Rozhoduj podle jeho funkce v této větě.*

**Example 1** – source `ud:CAC/n10w` (1945-1989, news), parameters `{"mode": "selected", "tag_names": "czech", "include_punctuation": false, "tagset_scope": "upos"}`

Input:

```json
{
 "text": "Tak odbory věnují pozornost ekonomické propagandě zaměřené na hospodářskou spolupráci a využívání sovětských zkušeností v našich závodech. SČSP připravuje různé soutěže jako ve znalostech ruštiny, v náboru předplatitelů sovětského tisku.",
 "words": [
  "našich"
 ]
}
```

Expected answer (default rendering `word_slash`):

```text
našich/DET
```

## `morph.feature_identify` – Určení mluvnických kategorií

Catalogue instruction seeds (final wording and variants come in #24):

- *Urči pád, číslo a rod slova „{word}“ v této větě.*
- *Urči mluvnické kategorie vyznačeného slova tak, jak je ve větě použito. Pokud některá kategorie u tohoto slova neexistuje, napiš „neurčuje se“.*
- *V jakém pádě je tady slovo „{word}“? Ve větě mi to nějak nesedí.*

**Example 1** – source `ud:PUD/w04010` (2010+, news), parameters `{"n_words": 1, "features": ["Number", "Animacy"]}`

Input:

```json
{
 "text": "Nicolai spolupracuje na různých Morriconeho filmových choreografiích, například na Metti, una sera a cena; některé z nich napsali společně. Nicméně kvůli neoficiální spolupráci se přátelství mezi těmito dvěma rozpadlo, což dalo podnět k právním sporům.",
 "word": "podnět",
 "features": "číslo, životnost"
}
```

Expected answer (default rendering `selected_answer`):

```text
číslo: jednotné; životnost: neživotný
```

**Example 2** – source `ud:PUD/n01049` (2010+, news), parameters `{"n_words": 1, "features": ["Tense"]}`

Input:

```json
{
 "text": "„Tahle odrůda pomáhá na bolesti zad, tato na nevolnosti, tento produkt vám pomůže v noci spát,“ říká Diterich z ředitelství společnosti v Denveru, Colorado, kde se tráva prodává legálně.",
 "word": "pomůže",
 "features": "čas"
}
```

Expected answer (default rendering `selected_answer`):

```text
přítomný
```
