// Seminarski rad: Propagacija gresaka kernela kroz slojeve Transformer modela
// Kompajlirati sa:  typst compile paper/main.typ

#set document(
  title: "Propagacija grešaka kernela kroz slojeve Transformer modela",
  author: ("Aleksa Anđelić", "Stefan Mladić"),
)
#set page(
  paper: "a4",
  margin: (x: 2.5cm, y: 2.5cm),
  numbering: "1",
  number-align: center,
)
#set text(font: "New Computer Modern", size: 11pt, lang: "sr")
#set par(justify: true, leading: 0.62em, first-line-indent: 1.2em, spacing: 0.75em)
#set heading(numbering: "1.1")
#show heading: set block(above: 1.3em, below: 0.8em)
#show heading.where(level: 1): set text(size: 14pt)
#show heading.where(level: 2): set text(size: 12pt)
#set math.equation(numbering: "(1)")
#show figure: set block(spacing: 1.2em)
#show figure.where(kind: image): set figure(supplement: [Slika])
#show figure.where(kind: table): set figure(supplement: [Tabela])
#show figure.where(kind: table): set figure.caption(position: top)
#show figure.caption: set text(size: 9.5pt)
#show raw: set text(size: 9pt)
#show link: set text(fill: rgb("#1a4d8f"))
#show bibliography: set heading(numbering: none)
#set table(stroke: 0.5pt + luma(120), inset: 5pt)
#show table: set text(size: 9.5pt)
#show table: set par(justify: false)
#set list(indent: 0.6em)

// ---------------------------------------------------------------- naslov
#align(center)[
  #text(size: 17pt, weight: "bold")[
    Propagacija grešaka kernela kroz slojeve \ Transformer modela:
    vizualizacija i analiza \ numeričkih odstupanja
  ]
  #v(0.8em)
  #text(size: 12pt)[Aleksa Anđelić, Stefan Mladić]
  #v(0.2em)
  Računarski fakultet, Beograd \
  Seminarski rad iz predmeta IS1 \
  Predmetni nastavnik: prof. dr Jelena Vasiljević \
  Decembar 2026.
]

#v(1em)

#block(inset: (x: 1.2cm))[
  #set par(first-line-indent: 0em)
  *Sažetak.* Rad ispituje kako se numerička odstupanja koja unose kerneli, na primer niža preciznost ili kvantizacija težina, šire kroz slojeve Transformer modela. Razvijen je alat KEP koji u jednom prolazu unapred snima aktivacije na svim relevantnim tačkama modela Qwen3-0.6B i poredi ih sa referentnim prolazom u float32 preciznosti, uz odvojeno praćenje doprinosa attention i FFN blokova. Alat podržava kvantizaciju težina, namerne bagove u attention-u i ubrizgavanje grešaka na pojedinačnim hook tačkama, a greška se meri relativnom i apsolutnom normom razlike na svakom sloju i KL divergencijom izlaza. Na kratkim promptovima apsolutna greška uneta u jednom sloju raste kroz naredne slojeve oko pet puta, ali relativna opada, jer norma rezidualnog toka raste brže. Na uzorku od 200 zadataka skupa GSM8K kvantizacija na 4 bita menja najverovatniji token odgovora u najviše 5 zadataka, i to samo tamo gde je margina referentnog modela mala. KL divergencija je za dva do tri reda veličine veća kod odgovora na koje je model manje siguran. Na svim generisanim pozicijama kvantizacija svih slojeva menja 8,5 % tokena za attention i 9,4 % za FFN, a greška jednog bloka već u narednom sloju prelazi u drugi. Od 11 888 ubrizganih grešaka po preciznosti, šum i zaokruživanje nijednom ne menjaju odgovor, a preokret najvišeg bita eksponenta menja ga u četvrtini slučajeva.

  #v(0.3em)
  *Ključne reči:* Transformer, numerička greška, kvantizacija, kernel, rezidualni tok, KL divergencija.
]

#v(0.5em)
#outline(title: [Sadržaj], indent: 1.2em, depth: 1)
#pagebreak()

// ---------------------------------------------------------------- 1. uvod
= Uvod

== Motivacija

Izvršavanje velikog jezičkog modela (engl. _large language model_, LLM) sastoji se od niza GPU kernela, odnosno programa koji izvode jednu operaciju, poput množenja matrica, softmaksa ili attention-a. Svaki kernel je realizacija matematičke operacije u aritmetici sa konačnom preciznošću. Različite implementacije iste operacije, na primer sa drugačijim redosledom sabiranja, spojenim (fuzionisanim) koracima ili preciznošću akumulacije, daju rezultate koji se razlikuju u poslednjim bitovima, jer sabiranje u pokretnom zarezu nije asocijativno @yuan2025understanding. Isti efekat imaju i namerne promene, kao što je kvantizacija težina na 8 ili 4 bita, koja se koristi da bi se smanjila potrošnja memorije.

Pojedinačno odstupanje je malo, ali model ima desetine slojeva i svaki sloj čita ono što je prethodni upisao u rezidualni tok. Postavlja se pitanje šta se dešava sa tim odstupanjem dalje: da li se prigušuje, da li raste i da li stiže do izlaza dovoljno veliko da promeni predviđeni token. Odgovor nije očigledan i, što je praktično važnije, ne može se pročitati iz same tačnosti na nekom testu, jer se tačnost menja tek kada greška pređe određeni prag.

== Istraživačka pitanja

Rad pokušava da odgovori na sledeća pitanja:

- *RQ1.* Kako se greška uneta u attention ili u FFN menja od sloja do sloja: da li raste, opada ili se stabilizuje?
- *RQ2.* Kako se uticaj kvantizacije attention-a na izlaz modela razlikuje od uticaja kvantizacije FFN-a, i zavisi li od sloja od kojeg kvantizacija počinje?
- *RQ3.* Koliko se greška prevodi u promenu izlaza, merenu KL divergencijom i slaganjem najverovatnijeg tokena, i zavisi li to od sigurnosti modela u odgovor?

Hipoteza koja stoji iza drugog pitanja je strukturna. Attention je jedino mesto u bloku na kojem tokeni razmenjuju informacije, pa bi greška u njemu mogla da pokvari kontekst cele rečenice, dok FFN obrađuje svaki token zasebno i njegova greška ostaje na poziciji tog tokena sve dok je neki kasniji attention ne pročita.

== Doprinos

Doprinosi rada su:

+ alat KEP (engl. _kernel error propagation_) koji snima sve aktivacije jednog prolaza u samoopisujući fajl i poredi dva prolaza na svakoj hook tački i svakoj poziciji;
+ metodologija merenja koja normalizuje grešku u odnosu na grešku obične niže preciznosti i koja proverava ponovljivost merenja;
+ implementiran skup perturbacija (kvantizacija, bagovi u attention-u, ubrizgane greške) kojima se kontrolisano uvodi greška u attention ili u FFN;
+ protokol na skupu GSM8K u kojem se zadaci dele po sigurnosti referentnog modela, što omogućava da se razlikuje greška koja menja odluku od greške koja je ne menja.

== Struktura rada

Poglavlje 2 daje potrebnu pozadinu, a poglavlje 3 pregled srodnih radova. Metodologija je u poglavlju 4, a implementacija u poglavlju 5. Rezultati su u poglavlju 6, diskusija i ograničenja u poglavlju 7, a zaključak u poglavlju 8.

// ---------------------------------------------------------------- 2. pozadina
= Pozadina

== Arhitektura Transformer modela

Eksperimenti se izvode na modelu Qwen3-0.6B @yang2025qwen3, koji je zasnovan na dekoderskoj arhitekturi Transformera @vaswani2017attention. Qwen3 koristi normalizaciju RMSNorm @zhang2019rmsnorm, rotacione pozicione kodove @su2021roformer, grupisani attention sa zajedničkim ključevima i vrednostima za više glava @ainslie2023gqa i FFN sa SwiGLU aktivacijom @shazeer2020glu. Parametri korišćenog modela dati su u @tab:model[tabeli].

#figure(
  table(
    columns: (auto, auto),
    align: (left, right),
    table.header[*Parametar*][*Vrednost*],
    [Broj slojeva], [28],
    [Dimenzija skrivenog stanja], [1024],
    [Glave upita / glave ključeva i vrednosti], [16 / 8],
    [Dimenzija jedne glave], [128],
    [Dimenzija FFN sloja], [3072],
    [Veličina rečnika], [151936],
  ),
  caption: [Parametri modela Qwen3-0.6B.],
) <tab:model>

Sloj $l$ prima stanje $x_l$ i proizvodi $x_(l+1)$ u dva koraka:

$ h_l = x_l + "Attn"_l ("RMSNorm"(x_l)), quad x_(l+1) = h_l + "FFN"_l ("RMSNorm"(h_l)). $ <eq:block>

Attention je pritom definisan kao

$ "Attn"(Q, K, V) = "softmax"((Q K^top) / sqrt(d_k) + M) V, $ <eq:attn>

gde je $M$ kauzalna maska koja zabranjuje tokenu da vidi tokene posle sebe.

== Rezidualni tok

Svaki sloj ne zamenjuje stanje, nego mu dodaje svoj doprinos, kao što pokazuje @eq:block[jednačina]. Zato se vektor $x_l$ naziva rezidualnim tokom (engl. _residual stream_) i može se posmatrati kao zajednički kanal u koji svaki sloj piše, a iz kojeg čitaju svi naredni slojevi @elhage2021mathematical. To je ujedno razlog zašto se greška uneta u ranom sloju ne gubi: ona ostaje zapisana u toku, i naredni slojevi je čitaju. Prikaz bloka sa tačkama u kojima se aktivacije snimaju dat je na @fig:block[slici].

Rezidualni tok se može pročitati u svakom sloju tako što se prosledi kroz završnu normalizaciju i matricu za izlaz iz rečnika, što je tehnika poznata kao _logit lens_ @nostalgebraist2020logit. Njena podešena varijanta, _tuned lens_, uči posebnu transformaciju za svaki sloj @belrose2023eliciting. U ovom radu se koristi jednostavna varijanta bez učenja, za poređenje raspodele tokena u srednjim slojevima sa raspodelom na izlazu.

#figure(
  {
    let b(t, c: luma(240)) = box(
      fill: c, stroke: 0.6pt, inset: (x: 6pt, y: 5pt), radius: 2pt, text(size: 9pt, t),
    )
    let arr = text(size: 11pt)[$arrow.r$]
    let lab(t) = text(size: 7.5pt, fill: luma(80), raw(t))
    align(center, grid(
      columns: 11,
      column-gutter: 2pt,
      row-gutter: 6pt,
      align: center + horizon,
      b[$x_l$], arr, b(c: rgb("#cfe2ff"))[RMSNorm \ + Attention], arr, b[$plus.o$], arr,
      b(c: rgb("#d3f0d6"))[RMSNorm \ + FFN], arr, b[$plus.o$], arr, b[$x_(l+1)$],
      [], [], lab("attn.hook_out"), [], [], [], lab("mlp.hook_out"), [], [], [], lab("hook_out"),
    ))
  },
  kind: image,
  caption: [Jedan sloj Transformera sa hook tačkama u kojima se snimaju aktivacije. Doprinos attention bloka i doprinos FFN bloka snimaju se pre sabiranja sa rezidualnim tokom, a izlaz sloja posle sabiranja.],
) <fig:block>

== Numerička odstupanja i kerneli

Brojevi se u modelu čuvaju u formatima konačne preciznosti. Format float32 ima 24 značajna bita, a bfloat16 samo 8. Zbog toga se rezultat sabiranja više brojeva menja kada se promeni redosled sabiranja, što se dešava kad se promeni raspored posla na GPU-u. Pokazano je da već promena veličine batch-a, broja GPU-ova ili tipa GPU-a može da izmeni generisani odgovor, a da je uzrok upravo neasocijativnost sabiranja pri ograničenoj preciznosti @yuan2025understanding. Zbog toga se u ovom radu svako merenje poredi sa ponovljenim merenjem iste konfiguracije, što je opisano u @sec:noise[odeljku].

== Kvantizacija

Kvantizacija težina zamenjuje svaku težinu celim brojem sa $b$ bita i faktorom skale. Najčešće se skala deli po grupi težina, na primer po 128 težina jednog reda matrice. Za 8 bita je u upotrebi postupak koji posebno obrađuje izuzetke u aktivacijama @dettmers2022llmint8, za 4 bita postoje postupci poput GPTQ @frantar2022gptq i formata NF4 iz rada o QLoRA @dettmers2023qlora. U ovom radu se koriste dve varijante. Prva je prava kvantizacija formatom NF4 putem biblioteke bitsandbytes, koja zahteva NVIDIA GPU. Druga je simulirana (engl. _fake_) kvantizacija, u kojoj se težine zaokruže na celobrojne nivoe, ali se množenje i dalje izvodi u pokretnom zarezu. Simulirana kvantizacija verno prenosi brojčanu grešku celobrojnog kernela, ali ne i njegovu brzinu.

// ---------------------------------------------------------------- 3. srodni radovi
= Srodni radovi

*Dijagnostika tihih grešaka.* Najbliži rad je Ekka, koji automatski otkriva tihe greške u implementacijama LLM inferencije @gu2026ekka. Njegova osnovna ideja je odnos grešaka (engl. _error ratio_): greška testirane implementacije se deli greškom pouzdane implementacije u istoj preciznosti, obe u odnosu na pouzdanu referencu pune preciznosti. Tako se razlikuje greška koja potiče od greške same preciznosti od greške koja potiče od buga. Autori navode empirijski prag od 1,5. U ovom radu se isti odnos primenjuje na svaku hook tačku, a ne samo na izlaz, kako bi se pratilo gde se greška pojavljuje i kako se menja po slojevima.

*Nedeterminizam i granice odluke.* Radovi o reproduktivnosti pokazuju da rezultat zavisi od konfiguracije sistema: veličina batch-a, broj i tip GPU-ova mogu da izmene odgovor modela čak i uz pohlepno dekodiranje @yuan2025understanding. Preokret tokena izazvan batch-om uglavnom se dešava kada su dva najverovatnija tokena skoro izjednačena, pa je moguće trenirati model sa regularizacijom margine radi smanjenja takvih preokreta @nagisettygari2026how. Isto povezivanje odluke i margine javlja se i kod kvantizacije, gde se ispituje koje odluke modela niža preciznost menja @wu2026which. U ovom radu se margina koristi na isti način, kao osnova za podelu GSM8K zadataka na klase.

*Ubrizgavanje grešaka.* Ubrizgavanje grešaka (engl. _fault injection_) je standardan način za proučavanje otpornosti na hardverske greške. Postoji studija na nivou instrukcija GPU-a za LLM inferenciju @chai2025analysis i analiza preokreta pojedinačnih bitova u jezičkim modelima i njihovim vizuelno-jezičkim parnjacima @wang2026analyzing. Ta istraživanja mere posledicu na izlazu, dok se ovde meri i put kojim greška stiže do izlaza.

*Osetljivost na kvantizaciju.* Osetljivost komponenti na kvantizaciju je predmet više radova. Pokazano je da vrsta komponente i identitet sloja bolje predviđaju osetljivost attention-a od greške rekonstrukcije @dewage2026component, a postoje i radovi o ulozi sloja pri mešovitoj preciznosti @hosseinpourfardi2026from, o slojevima u kvantizaciji KV keša @li2025kvtuner, o različitoj važnosti ključeva i vrednosti @hariri2025quantize i o osetljivosti na osnovu Hesijana @dong2019hawq. Ti radovi određuju koliko bita dodeliti kom delu modela, a ovaj rad ispituje kako se greška koju takva dodela uvodi dalje prenosi kroz mrežu.

*Interpretabilnost.* Hook tačke i čitanje rezidualnog toka u srednjim slojevima potiču iz literature o interpretabilnosti modela @nostalgebraist2020logit @belrose2023eliciting. Alat TransformerLens @nanda2022transformerlens omogućava pristup tim tačkama i koristi se i ovde.

// ---------------------------------------------------------------- 4. metodologija
= Metodologija

== Model i okruženje

Svi eksperimenti koriste Qwen3-0.6B @yang2025qwen3. Model se učitava bibliotekom Transformers @wolf2020transformers i uvija omotačem `TransformerBridge` iz biblioteke TransformerLens @nanda2022transformerlens, koji izlaže hook tačke. Izvršavanje se radi u PyTorch-u @ansel2024pytorch. Za Qwen3 omotač koristi sopstvenu "eager" implementaciju attention-a, pa se u ovom radu ne poredi "eager" sa "sdpa" realizacijom attention-a; takvo poređenje kroz isti omotač ne bi dalo različite brojeve.

Referenca je model u float32 preciznosti. Perturbacije iz eksperimenata E1 do E7 i iz GSM8K protokola izvode se takođe u float32 preciznosti i porede sa float32 referencom, pa je u tim eksperimentima izvor greške samo perturbacija. Preciznost bfloat16 koristi se u prolazima _baseline_, _repeat_ i _int4_ (@sec:noise[odeljak]) i u jednoj od dve serije ubrizgavanja grešaka (@sec:pert[odeljak]).

== Snimanje aktivacija

Jedan prolaz unapred, nazvan _Run_, snima aktivacije na hook tačkama zajedno sa metapodacima potrebnim za tumačenje: konfiguracijom (tip podataka, vrsta attention-a, kvantizacija), perturbacijom i verzijama biblioteka. Rezultat se čuva kao jedan samoopisujući fajl u formatu safetensors @safetensors, pa se dva prolaza mogu uporediti i naknadno. Za sve perturbacije u eksperimentima snimaju se tri tenzora po sloju: rezidualni tok, doprinos attention-a i doprinos FFN-a (@tab:hooks[tabela]), kao i logiti.

#figure(
  table(
    columns: (auto, 1fr),
    align: (left, left),
    table.header[*Hook tačka*][*Sadržaj*],
    [`blocks.N.hook_out`], [rezidualni tok posle sloja $N$],
    [`blocks.N.attn.hook_out`], [doprinos attention-a sloja $N$ pre sabiranja],
    [`blocks.N.mlp.hook_out`], [doprinos FFN-a sloja $N$ pre sabiranja],
    [`unembed.hook_out`], [logiti, tj. izlaz modela],
  ),
  caption: [Hook tačke koje se snimaju u svim eksperimentima.],
) <tab:hooks>

== Metrike <sec:metrics>

Neka je $x$ aktivacija referentnog prolaza, a $x'$ aktivacija perturbovanog prolaza na istoj hook tački i istoj poziciji tokena. Računaju se: relativna greška $L_2$ norme, kosinusna sličnost i najveće apsolutno odstupanje,

$ "rel"(x, x') = norm(x - x')_2 / norm(x)_2, quad cos(x, x') = (x dot x') / (norm(x)_2 norm(x')_2), quad max_i |x_i - x'_i|. $ <eq:metrics>

Proračun se radi u float64 preciznosti da bi sama metrika unela što manje greške. Hook tačke se porede po pozicijama tokena. Vrednosti attention skorova koje su maskirane u oba prolaza isključuju se iz poređenja.

*Odnos grešaka.* Prema ideji iz rada Ekka @gu2026ekka, greška perturbovanog prolaza se deli greškom obične niže preciznosti. Neka su $x_"test"$ aktivacija testiranog prolaza, $x_"base"$ aktivacija prolaza u bfloat16 bez perturbacije i $x_"ref"$ aktivacija float32 reference. Odnos grešaka je

$ R = norm(x_"test" - x_"ref")_2 / norm(x_"base" - x_"ref")_2. $ <eq:ratio>

Vrednost $R = 1$ znači da je testirani prolaz od reference udaljen koliko i obični bfloat16, a $R >> 1$ da perturbacija unosi grešku znatno veću od one koju bi uneo sam bfloat16. Odnos se računa po tenzoru (Frobenijusova norma po pozicijama) za svaku hook tačku. Ekka koristi prag $R = "1,5"$ za otkrivanje buga u implementaciji. Kod ubrizganih grešaka se odnos računa na logitima poslednje pozicije, pa se proverava i da li isti prag izdvaja greške koje menjaju odgovor (@sec:faults[odeljak]).

*Greška na izlazu.* Na logitima se računa KL divergencija raspodele referentnog modela u odnosu na raspodelu perturbovanog modela, na temperaturi 1, i slaganje najverovatnijeg tokena (top-1),

$ D_"KL" (p_"ref" parallel p_"test") = sum_v p_"ref" (v) log (p_"ref" (v)) / (p_"test" (v)). $ <eq:kl>

Top-1 je jednak 1 ako oba modela daju isti najverovatniji token, a 0 inače. Promena odgovora se u radu definiše kao top-1 jednak 0 na poziciji koja predviđa odgovor.

*Pozicija merenja.* U srednjim slojevima norma rezidualnog toka prvog tokena je daleko veća od norme ostalih tokena. U probnim merenjima na modelu SmolLM2-135M @allal2025smollm2 ona iznosi oko 19 900, a norme ostalih tokena u slojevima 11 do 27 kreću se od 110 do 700. Isto važi i za Qwen3-0.6B: norma prvog tokena je u slojevima 2 do 25 oko 6 600, a medijana norme ostalih tokena raste od oko 12 do oko 510. Prosekom preko svih pozicija bi stoga dominirao prvi token. Zbog toga se greška po slojevima izveštava na poslednjoj poziciji, odakle se čita sledeći token, kao medijana preko pet promptova.

== Šum merenja i determinizam <sec:noise>

Da bi se razlikovala perturbacija od slučajnog šuma GPU-a, prolaz u bfloat16 se snima dva puta, kao _baseline_ i kao _repeat_, sa istom konfiguracijom. Ako je izvršavanje determinističko, njihova razlika je nula, pa je prema @eq:ratio[jednačini] odnos grešaka za _repeat_ tačno 1. Svaka druga vrednost znači da je GPU nedeterminističan i da se ta vrednost mora uzeti kao donja granica šuma. U tu svrhu se izvršavanje čini ponovljivim: fiksira se seme (0), podešava se alokacija radnog prostora cuBLAS biblioteke i uključuju se determinističke operacije u PyTorch-u.

Plan eksperimenata sadrži i ugrađenu proveru ponovljivosti. Kvantizacija na 4 bita od sloja $k = 0$ u eksperimentu E3 ista je perturbacija kao kvantizacija svih slojeva u E1, a isto važi za E4 i E2. Ti parovi se izvršavaju nezavisno, svaki sa ponovo učitanim modelom, pa svaka razlika između njih predstavlja šum merenja.

== Perturbacije <sec:pert>

Perturbacije se dele u tri porodice (@tab:pert[tabela]). Prva je simulirana kvantizacija težina projekcija attention-a (q, k, v, o) ili FFN-a (gate, in, out). Za težinu $w$ u grupi od 128 ulaznih težina jednog izlaznog reda korak kvantizacije i kvantizovana težina su

$ Delta = (max abs(w)) / (2^(b-1) - 1), quad hat(w) = Delta dot op("round")(w / Delta), $ <eq:quant>

pa za 4 bita važe nivoi od $-7$ do $7$, a za 8 bita od $-127$ do $127$. Na primer, ako je najveća težina u grupi po apsolutnoj vrednosti 0,7, korak za 4 bita je $"0,7" slash 7 = "0,1"$, pa se težina 0,234 zaokružuje na 0,2 i greška iznosi 0,034. Za 8 bita korak je $"0,7" slash 127 approx "0,0055"$, ista težina postaje približno 0,2315, a greška je oko 0,0025. Jedna velika težina u grupi povećava korak, a time i grešku svih ostalih, i zato se kvantizuje po malim grupama. Kvantizacija počinje od sloja $k$ i obuhvata sve naredne slojeve, a slojevi ispod $k$ ostaju nepromenjeni.

Druga porodica su namerni bagovi u attention-u jednog sloja, koji liče na greške u kernelu. Treća su ubrizgane greške na jednoj hook tački: šum (relativno multiplikativan), zaokruživanje na zadati broj značajnih bita, preokret jednog bita i potpuni gubitak izlaza. Ubrizgane greške se primenjuju na mnogim mestima: upiti, ključevi i vrednosti jedne glave, izlaz glave, izlaz normalizacija, doprinosi attention-a i FFN-a, skriveni sloj FFN-a, ulaz i završna normalizacija. Mreža svih mesta, vrsta i veličina grešaka izvršava se dva puta, jednom sa modelom u float32 i jednom u bfloat16, posle po jednog čistog prolaza u svakoj preciznosti. Tačan odgovor je najverovatniji token čistog float32 prolaza.

Mreža obuhvata 1 486 mesta: po 53 u svakom od 28 slojeva, uz ulaz i završnu normalizaciju. Na svakom mestu se ubrizgava osam vrsta grešaka: šum od 1 % i 10 %, zaokruživanje na 6, 4 i 2 značajna bita, preokret najvišeg bita mantise, preokret najvišeg bita eksponenta i gubitak izlaza. To je 11 888 grešaka po preciznosti, svaka u zasebnom prolazu. Kod preokreta se menja jedan bit jednog nasumično izabranog elementa, a ostale greške zahvataju ceo tenzor, odnosno celu glavu. Prompt je pitanje o glavnom gradu Francuske sa započetim odgovorom, a čist model odgovara tokenom _Paris_ sa verovatnoćom 0,946.

#figure(
  table(
    columns: (auto, 1fr, auto),
    align: (left, left, left),
    table.header[*Perturbacija*][*Efekat*][*Parametri*],
    [Kvantizacija], [simulirana int8 ili int4 kvantizacija težina attention-a ili FFN-a], [meta, bitovi, grupa 128, prvi sloj],
    [Bag `scale`], [izlaz attention-a jednog sloja množi se sa $s$], [sloj, $s = 2$],
    [Bag `noise`], [ključevi jednog sloja množe se sa $1 + sigma epsilon$, $epsilon tilde cal(N)(0, 1)$], [sloj, $sigma = "0,1"$],
    [Bag `mask`], [uklanja se kauzalna maska jednog sloja: maskirani skorovi postaju 0], [sloj],
    [Ubrizgana greška], [šum, zaokruživanje, preokret bita ili gubitak izlaza na jednoj hook tački], [mesto, vrsta, veličina],
  ),
  caption: [Porodice perturbacija.],
) <tab:pert>

== Plan eksperimenata

Eksperimenti E1 do E7 (@tab:exp[tabela]) pokrivaju kvantizaciju attention-a i FFN-a posebno, na svim slojevima i počev od sloja $k$, kao i bagove u srednjem sloju (sloj 14). Eksperiment E5, zaokruživanje težina na 16 bita, je izostavljen, jer su težine korišćenih modela već sačuvane u bfloat16, pa zaokruživanje na taj format ne menja nijednu težinu. Alat izvršava plan na pet kratkih promptova (ukupno 29 tokena), a svaki perturbovani model se učitava iznova da se perturbacije ne bi nagomilavale. Isti plan se zatim izvršava i na skupu GSM8K (@sec:gsm[odeljak]). Ubrizgavanje grešaka izvodi se odvojeno, na jednom promptu (@sec:pert[odeljak]).

#figure(
  table(
    columns: (auto, 1fr, auto),
    align: (left, left, left),
    table.header[*Oznaka*][*Perturbacija*][*Pokretanja po promptu*],
    [E1], [attention, int8 i int4, svi slojevi], [2],
    [E2], [FFN, int8 i int4, svi slojevi], [2],
    [E3], [attention, int4 od sloja $k$, za svako $k$], [28],
    [E4], [FFN, int4 od sloja $k$, za svako $k$], [28],
    [E6], [izlaz attention-a pomnožen sa 2, sloj 14], [1],
    [E7], [šum 0,1 na ključevima i uklonjena kauzalna maska, sloj 14], [2],
  ),
  caption: [Plan eksperimenata. Ukupno 63 perturbovana modela po prompt-u.],
) <tab:exp>

== Protokol na skupu GSM8K <sec:gsm>

Kratki promptovi pokazuju kako se greška širi, ali ne govore ništa o tome kada ona menja odluku modela. Zato se isti plan eksperimenata ponavlja na uzorku od 200 zadataka iz test skupa GSM8K @cobbe2021gsm8k, izabranih nasumično sa fiksnim semenom 0. Referentni model u float32 preciznosti odgovara pohlepnim dekodiranjem, uz šablon za razgovor, isključeno razmišljanje i najviše 256 novih tokena. Odgovor je poslednji broj u izlazu, a margina odgovora je razlika najvećeg i drugog logita na prvom tokenu tog broja. Zadaci se dele u četiri klase:

- *sure*: tačan odgovor, margina u gornjoj trećini među tačnim odgovorima;
- *mid*: tačan odgovor, margina u srednjoj trećini;
- *unsure*: tačan odgovor, margina u donjoj trećini;
- *wrong*: odgovor nije jednak tačnom.

Svaki perturbovani model zatim čita prompt i odgovor referentnog modela, a raspodela sledećeg tokena se poredi sa referentnom na svakoj generisanoj poziciji (KL i top-1). Rezultat se izveštava na poziciji koja predviđa odgovor. Pošto perturbovani model čita odgovor referentnog modela, a ne generiše sopstveni, greške se ne gomilaju kroz dekodiranje, nego se meri efekat perturbacije na istom tekstu.

// ---------------------------------------------------------------- 5. implementacija
= Implementacija

Implementacija je u Python paketu `kep`, a zavisnosti se vode alatom `uv`. Tabele rezultata obrađuju se bibliotekom Polars @polars, a konfiguracije i perturbacije su opisane modelima biblioteke Pydantic @pydantic. Pregled modula dat je u @tab:modules[tabeli].

#figure(
  table(
    columns: (auto, 1fr),
    align: (left, left),
    table.header[*Modul*][*Uloga*],
    [`run`], [klasa `Run`: snimanje aktivacija jednog prolaza, čuvanje i učitavanje],
    [`capture`], [konfiguracije prolaza (`ref`, `baseline`, `repeat`, `int4`), učitavanje modela, ponovljivost],
    [`compare`], [poređenje dva prolaza po hook tački i poziciji, odnos grešaka, KL i top-1 na logitima],
    [`quant`], [prava kvantizacija (bitsandbytes, NF4) za testirane konfiguracije],
    [`perturb`], [simulirana kvantizacija i bagovi u attention-u],
    [`fault`], [ubrizgane greške na jednoj hook tački],
    [`sweep`], [ubrizgavanje grešaka po celoj mreži i merenje na poslednjoj poziciji],
    [`experiments`], [plan i izvršavanje eksperimenata E1 do E7],
    [`gsm8k`], [protokol na skupu GSM8K],
  ),
  caption: [Moduli paketa `kep`.],
) <tab:modules>

Ponovljivost se obezbeđuje na jednom mestu, pre svakog snimanja (@sec:noise[odeljak]). Svaka perturbacija učitava svež model, što je presudno za ispravnost, jer simulirana kvantizacija menja težine u mestu. Jedan snimljeni prolaz za prompt od 5 tokena zauzima oko 5 MB na disku (tri tenzora po sloju i logiti). Svi prolazi jednog prompta, to jest referentni i 63 perturbovana, zauzimaju oko 300 MB, pa za pet promptova (29 tokena) eksperimenti zahtevaju oko 1,8 GB.

*Hardver.* Eksperimenti E1 do E7 na kratkim promptovima i ubrizgavanje grešaka izvođeni su na CPU-u. GSM8K protokol zahteva GPU. GSM8K rezultati prikazani u poglavlju 6 dobijeni su na kartici NVIDIA GeForce RTX 4070 sa 12 GB memorije, sa 8 zadataka po batch-u pri generisanju i 2 teksta po batch-u pri poređenju. Vršna potrošnja memorije iznosila je 6,9 GiB. Batch od 16 zadataka, koji staje na kartici sa 16 GB, ovde nije stao u memoriju.

// ---------------------------------------------------------------- 6. rezultati
= Rezultati

== Ponovljivost merenja <sec:rep>

Parovi istih perturbacija iz E1 i E3, odnosno E2 i E4, daju potpuno iste vrednosti. Na kratkim promptovima se poklapa svih 9 918 izmerenih vrednosti po paru, a na skupu GSM8K, koji je izvršavan na GPU-u, svih 78 556 vrednosti po paru. Najveća razlika je tačno 0. Pod istom konfiguracijom merenje je dakle ponovljivo do poslednjeg bita, pa i najmanje izmerene vrednosti KL divergencije potiču od perturbacije, a ne od slučajnog šuma GPU-a. Ovo ne govori ništa o drugim konfiguracijama, na primer o drugoj veličini batch-a.

== Propagacija kvantizacione greške kroz slojeve <sec:prop>

@fig:heat[Slika] prikazuje relativnu grešku rezidualnog toka za E3 i E4. Red je prvi kvantizovani sloj $k$, a kolona sloj u kojem se greška meri. Ispod dijagonale greška je tačno 0, jer slojevi pre $k$ nisu menjani.

#figure(
  placement: auto,
  image("figures/propagation_heatmap.png", width: 100%),
  caption: [Relativna $L_2$ greška rezidualnog toka na poslednjem tokenu pri kvantizaciji na 4 bita od sloja $k$ nadalje. Medijana preko pet promptova.],
) <fig:heat>

*Relativna greška raste, a zatim se stabilizuje.* Kada su kvantizovani svi slojevi attention-a ($k = 0$), relativna greška raste od 0,136 posle prvog sloja do najviše 0,396 posle sloja 15, a zatim opada na 0,273 posle poslednjeg. Za FFN raste od 0,104 do 0,330 posle sloja 17 i završava na 0,249. Greška se dakle ne gomila neograničeno, iako svaki sloj dodaje novu.

*Kasniji početak daje manju grešku.* Posle poslednjeg sloja relativna greška za attention iznosi 0,273 pri $k = 0$, 0,165 pri $k = 12$ i 0,038 pri $k = 27$, a za FFN 0,249, 0,184 i 0,071. Kvantizacija samo poslednjeg FFN-a unosi skoro dvostruko veću grešku od kvantizacije samo poslednjeg attention-a.

*Broj bita ima veći uticaj od izbora bloka.* @tab:out[Tabela] sažima perturbacije na kratkim promptovima i na skupu GSM8K. Prelazak sa 8 na 4 bita povećava korak kvantizacije $127 slash 7 approx 18$ puta. Relativna greška posle poslednjeg sloja pritom raste 21 put za attention i 13 puta za FFN, dok medijana KL-a u klasi _unsure_ raste 203, odnosno 248 puta. To je bliže kvadratu koraka nego samom koraku, što se i očekuje, jer je KL divergencija za male promene raspodele približno kvadratna funkcija promene.

#figure(
  placement: auto,
  table(
    columns: (1.75fr, 1fr, 1.05fr, 1.05fr, 1.15fr, 1.1fr),
    align: (left, right, right, right, right, right),
    table.header[*Perturbacija*][*Rel. greška*][*KL kratki*][*KL _unsure_*][*Odgovori*][*Tokeni*],
    [attention int8 (E1)], [0,013], [$"5,7" dot 10^(-4)$], [$"1,6" dot 10^(-5)$], [0], [0,4 %],
    [attention int4 (E1)], [0,273], [$"5,8" dot 10^(-1)$], [$"3,3" dot 10^(-3)$], [4], [8,5 %],
    [FFN int8 (E2)], [0,019], [$"8,1" dot 10^(-4)$], [$"7,3" dot 10^(-5)$], [0], [0,5 %],
    [FFN int4 (E2)], [0,249], [$"3,2" dot 10^(-1)$], [$"1,8" dot 10^(-2)$], [5], [9,4 %],
    [skaliranje $times 2$ (E6)], [0,094], [$"2,2" dot 10^(-2)$], [$"2,4" dot 10^(-3)$], [3], [4,7 %],
    [šum na ključevima (E7)], [0,013], [$"4,2" dot 10^(-4)$], [$"3,3" dot 10^(-5)$], [0], [0,7 %],
    [bez maske (E7)], [$"9,8" dot 10^(-5)$], [$"1,3" dot 10^(-7)$], [$"5,4" dot 10^(-7)$], [0], [0,1 %],
  ),
  caption: [Greška i njen uticaj na izlaz. Relativna greška (posle poslednjeg sloja) i prvi KL su medijane preko pet kratkih promptova na poslednjem tokenu. Ostale kolone su sa skupa GSM8K: medijana KL-a na tokenu odgovora u klasi _unsure_, broj promenjenih odgovora od 200 i udeo svih generisanih pozicija na kojima se menja najverovatniji token.],
) <tab:out>

*Razlike između promptova su velike.* @tab:prompts[Tabela] prikazuje KL na poslednjem tokenu za svaki prompt posebno. Pri 4 bita FFN daje veći KL u tri prompta, a attention u dva, i to sa odnosom i do 18 puta. Pri 8 bita nijedan od pet odgovora se ne menja. Medijane preko pet promptova zato treba čitati kao red veličine.

#figure(
  placement: auto,
  table(
    columns: (1.9fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, right, right, right, right),
    table.header[*Prompt*][*Attn int8*][*Attn int4*][*FFN int8*][*FFN int4*],
    [The capital of France is], [0,0003], [0,580], [0,0008], [0,131],
    [The Eiffel Tower is in the city of], [0,0029], [2,118], [0,0085], [2,828 $ast$],
    [Two plus two equals], [0,0024], [0,809 $ast$], [0,0016], [0,315 $ast$],
    [The opposite of hot is], [0,0004], [0,080], [0,0004], [0,276],
    [Water freezes at zero degrees], [0,0006], [0,032], [0,0002], [0,601],
  ),
  caption: [KL divergencija na poslednjem tokenu po promptu pri kvantizaciji svih slojeva (E1 i E2). Zvezdica označava da se najverovatniji sledeći token promenio.],
) <tab:prompts>

*Prvi token je poseban slučaj.* Pri kvantizaciji FFN-a na 4 bita relativna greška prvog tokena posle poslednjeg sloja iznosi 2,21, prema medijani 0,28 na ostalim pozicijama, a KL na prvoj poziciji dostiže 3,3. Kod attention-a je suprotno: relativna greška prvog tokena je 0,04, a ostalih 0,27. Ovo potvrđuje da bi prosek preko svih pozicija dao pogrešnu sliku.

== Prenos greške između attention-a i FFN-a <sec:comp>

Rezidualni tok sabira doprinose oba bloka, pa se iz njega ne vidi odakle greška potiče. Zato se greška meri i na samom doprinosu svakog bloka, pre sabiranja. @fig:comp[Slika] prikazuje kako se menja doprinos oba bloka kada je kvantizovan samo jedan od njih.

#figure(
  placement: auto,
  image("figures/component_error.png", width: 100%),
  caption: [Relativna greška doprinosa attention-a i FFN-a po slojevima kada je na 4 bita kvantizovan samo attention (levo) ili samo FFN (desno). Poslednji token, medijana preko pet promptova.],
) <fig:comp>

*Greška prelazi u blok koji nije menjan.* Kada je kvantizovan samo FFN, težine attention-a su netaknute, pa je njegova greška u sloju 0 tačno 0. Već u sloju 1 iznosi 0,15, u sloju 7 dostiže 0,49, a najviše 0,58 u sloju 13. Obrnuto, kada je kvantizovan samo attention, doprinos nepromenjenog FFN-a odstupa za 0,18 već u sloju 0, a do 0,72 u sloju 14. Od sedmog sloja nadalje greška nepromenjenog bloka je uporediva sa greškom kvantizovanog. Uzrok je to što oba bloka čitaju isti rezidualni tok, pa ispravan blok računa tačno, ali nad pogrešnim ulazom.

*Doprinosi odstupaju više od toka.* Najveća relativna greška doprinosa pri kvantizaciji attention-a je 0,76, dok je najveća greška rezidualnog toka 0,40. Tok sadrži zbir svih prethodnih doprinosa, čija je norma velika u odnosu na doprinos jednog sloja, pa je njegova relativna greška manja. Za otkrivanje greške u kernelu zato je osetljivije meriti izlaz bloka nego stanje posle njega.

== Bagovi u jednom sloju attention-a <sec:bugs>

U eksperimentima E6 i E7 kvari se samo sloj 14, pa svaka promena greške u narednim slojevima potiče od samog modela, a ne od novih perturbacija. To je najčistije merenje propagacije u ovom radu (@fig:bugs[slika]).

#figure(
  placement: auto,
  image("figures/bug_propagation.png", width: 100%),
  caption: [Propagacija greške unete samo u attention sloja 14: relativna (levo) i apsolutna (desno) $L_2$ greška rezidualnog toka na poslednjem tokenu. Medijana preko pet promptova, logaritamska skala.],
) <fig:bugs>

*Apsolutna greška raste, a relativna opada.* Kod skaliranja apsolutna greška raste od 10,8 posle sloja 14 do 53,8 posle poslednjeg, a kod šuma od 1,45 do 7,65, dakle u oba slučaja oko pet puta. Norma rezidualnog toka u istom rasponu poraste oko 11 puta, od 52 do 570. Zato relativna greška pada približno na polovinu: od 0,194 do 0,094 kod skaliranja i od 0,028 do 0,013 kod šuma. Greška se ne briše, nego je kasniji slojevi nadjačavaju sopstvenim doprinosima.

*Uklonjena maska pokazuje prenos greške između tokena.* Poslednji token nema tokene posle sebe, pa ga uklanjanje maske u sloju 14 ne menja: greška je na njemu posle tog sloja tačno 0. Već posle sloja 15 ona postoji, jer poslednji token tada kroz attention čita prethodne tokene, koji jesu pogrešni. Ovo je neposredan prikaz mehanizma iz polazne hipoteze.

*Isti bag je skoro nevidljiv na izlazu.* Relativna greška ostaje reda $10^(-4)$, a KL reda $10^(-7)$. Moguće objašnjenje je način na koji je bag uveden: maskirani skorovi postaju 0, a ako su skorovi dozvoljenih tokena znatno veći, budući tokeni posle softmaksa dobijaju zanemarljivu težinu. Sami skorovi nisu snimljeni, pa ovo nije provereno. Nalaz je ipak praktično važan, jer pokazuje da logički ozbiljan bag može da prođe neprimećeno ako se posmatra samo izlaz.

== GSM8K <sec:gsm-res>

Od 200 zadataka, 107 (53,5 %) referentni model rešava tačno, a 93 ne. Tačni odgovori su podeljeni na tri skoro jednake klase po margini: 36 u klasi _sure_, 35 u klasi _mid_ i 36 u klasi _unsure_ (@tab:classes[tabela]). Zbog približno 36 zadataka po klasi, krive tačnih klasa su šumovite: jedan zadatak odgovara promeni od oko tri procentna poena u udelu promenjenih odgovora.

#figure(
  table(
    columns: (auto, auto, auto),
    align: (left, right, right),
    table.header[*Klasa*][*Broj zadataka*][*Udeo*],
    [sure], [36], [18,0 %],
    [mid], [35], [17,5 %],
    [unsure], [36], [18,0 %],
    [wrong], [93], [46,5 %],
    [ukupno], [200], [100 %],
  ),
  caption: [Raspodela zadataka po klasama sigurnosti referentnog modela.],
) <tab:classes>

@fig:gsm8k[Slika] prikazuje rezultate E3 (kvantizacija attention-a, levo) i E4 (kvantizacija FFN-a, desno), pri čemu je na horizontalnoj osi prvi sloj od kojeg počinje kvantizacija na 4 bita. Gornji red je udeo odgovora koji se menja, a donji medijana KL divergencije na poziciji odgovora.

#figure(
  placement: auto,
  image("figures/gsm8k_propagation.png", width: 100%),
  caption: [GSM8K, kvantizacija na 4 bita od sloja $k$ nadalje: udeo promenjenih odgovora (gore) i medijana KL divergencije na tokenu odgovora (dole), za attention (levo) i FFN (desno), po klasama sigurnosti.],
) <fig:gsm8k>

*Promena odgovora je retka.* Udeo odgovora čiji se najverovatniji token menja ne prelazi 5 % ni u jednoj klasi, ni za jedan blok (vertikalna osa gornjeg reda ide samo do 10 %). Najviši je u klasi _wrong_, 4,3 %, što su 4 zadatka od 93, i to kada kvantizacija počinje u prvim slojevima. Sa kasnijim početkom taj udeo uglavnom opada i na kraju pada na nulu. U klasama _sure_ i _mid_ nema nijedne promene, a u klasi _unsure_ menja se samo jedan zadatak od 36 (2,8 %), i to samo za FFN i $k <= 8$. Pošto je reč o najviše četiri zadatka po tački, iz gornjeg reda se ne mogu pouzdano porediti klase ni blokovi, pa se poređenja zasnivaju na KL divergenciji.

*Menjaju se samo odgovori sa malom marginom.* Preko sva 63 perturbovana modela odgovor se menja u ukupno šest različitih zadataka, pet iz klase _wrong_ i jedan iz klase _unsure_. Njihove margine su između 0,25 i 2,62, dok je medijana margine svih 200 zadataka 10,5. Na ostalim generisanim pozicijama promene su češće: kvantizacija svih slojeva na 4 bita menja najverovatniji token na 8,5 % pozicija za attention i na 9,4 % za FFN (@tab:out[tabela]).

*KL divergencija opada sa kasnijim početkom kvantizacije.* U klasi _unsure_ medijana KL-a pada od $"3,3" dot 10^(-3)$ pri $k = 0$ do $"1,5" dot 10^(-5)$ pri $k = 27$ za attention i od $"1,8" dot 10^(-2)$ do $"3,9" dot 10^(-4)$ za FFN. Pad nije ravnomeran: za attention u toj klasi KL ostaje između $"2,0" dot 10^(-3)$ i $"4,3" dot 10^(-3)$ sve do $k = 15$, a tek onda jasno opada. Pošto kvantizacija počinje od sloja $k$ i obuhvata sve naredne, $k = 0$ znači 28 kvantizovanih slojeva, a $k = 27$ samo jedan. Pad krive zato odražava i broj perturbovanih slojeva, a ne samo njihov položaj.

*Klase se razdvajaju za nekoliko redova veličine.* Klasa _unsure_ ima najveći KL, a klasa _sure_ najmanji pri svakom $k$. Između njih su klase _wrong_ i _mid_. Kod attention-a je _wrong_ uvek iznad _mid_, ali se pri $k = 17$ skoro izjednače, a kod FFN-a se krive ukrštaju između $k = 9$ i $k = 14$. Razlika između klasa _sure_ i _unsure_ je oko dva do tri reda veličine, na primer $"6,7" dot 10^(-6)$ prema $"3,3" dot 10^(-3)$ pri $k = 0$ za attention. Ovo je donekle očekivano, jer su klase određene marginom: pri maloj margini i mala smetnja pomera raspodelu više. U skladu je sa radovima koji povezuju promene odluka sa marginom @wu2026which @nagisettygari2026how.

*Veza sa marginom važi i bez podele na klase.* Pošto su granice klasa proizvoljne, @fig:margin[slika] prikazuje svih 200 zadataka pojedinačno. Spirmanova korelacija između margine i KL-a iznosi $-"0,89"$ za attention i $-"0,88"$ za FFN, dakle što je margina veća, to je pomeraj manji. Svi promenjeni odgovori nalaze se na levom kraju grafika. To objašnjava i položaj klase _wrong_: ona nije određena marginom, pa sadrži i vrlo sigurne pogrešne odgovore, sa marginama od 0,25 do 15,4.

#figure(
  placement: auto,
  image("figures/margin_kl.png", width: 100%),
  caption: [GSM8K: margina referentnog modela i KL divergencija na tokenu odgovora pri kvantizaciji svih slojeva na 4 bita. Svaka tačka je jedan zadatak.],
) <fig:margin>

*Isti redosled važi za sve perturbacije.* @tab:klclass[Tabela] prikazuje medijanu KL-a za svaku klasu i za perturbacije koje nisu na @fig:gsm8k[slici]. Klasa _unsure_ je uvek najviša, a _sure_ uvek najniža, i to 360 do 1 570 puta. Skaliranje attention-a u samo jednom sloju pomera izlaz približno koliko i kvantizacija attention-a u svih 28 slojeva na 4 bita. Kvantizacija na 8 bita, bilo kog bloka, daje manji KL i od jednog i od drugog, od oko 30 do 800 puta, zavisno od klase.

#figure(
  placement: auto,
  table(
    columns: (1.6fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, right, right, right, right),
    table.header[*Perturbacija*][_sure_][_mid_][_unsure_][_wrong_],
    [attention int8 (E1)], [$"1,5" dot 10^(-8)$], [$"6,9" dot 10^(-8)$], [$"1,6" dot 10^(-5)$], [$"2,8" dot 10^(-7)$],
    [attention int4 (E1)], [$"6,7" dot 10^(-6)$], [$"4,8" dot 10^(-5)$], [$"3,3" dot 10^(-3)$], [$"1,9" dot 10^(-4)$],
    [FFN int8 (E2)], [$"6,3" dot 10^(-8)$], [$"2,9" dot 10^(-7)$], [$"7,3" dot 10^(-5)$], [$"6,5" dot 10^(-7)$],
    [FFN int4 (E2)], [$"2,4" dot 10^(-5)$], [$"1,2" dot 10^(-4)$], [$"1,8" dot 10^(-2)$], [$"2,2" dot 10^(-4)$],
    [skaliranje $times 2$ (E6)], [$"6,6" dot 10^(-6)$], [$"5,5" dot 10^(-5)$], [$"2,4" dot 10^(-3)$], [$"9,4" dot 10^(-5)$],
    [šum na ključevima (E7)], [$"3,5" dot 10^(-8)$], [$"2,3" dot 10^(-7)$], [$"3,3" dot 10^(-5)$], [$"1,3" dot 10^(-6)$],
    [bez maske (E7)], [$"3,5" dot 10^(-10)$], [$"2,2" dot 10^(-9)$], [$"5,4" dot 10^(-7)$], [$"5,1" dot 10^(-9)$],
  ),
  caption: [GSM8K: medijana KL divergencije na tokenu odgovora po klasi, za perturbacije koje obuhvataju sve slojeve (E1, E2) ili samo sloj 14 (E6, E7).],
) <tab:klclass>

*FFN uglavnom, ali ne uvek, više pomera izlaz.* Pri $k = 0$ je medijana KL-a za FFN veća nego za attention u sve četiri klase: 5,5 puta za _unsure_, 3,6 za _sure_, 2,5 za _mid_ i 1,2 za _wrong_. Pri $k = 27$ odnosi su još veći: 26, 4,7, 6,8 i 3,0 puta. U sredini mreže odnos se međutim obrće. Attention daje veći KL u klasi _unsure_ za $k$ od 13 do 18 (osim 15), u klasama _sure_ i _mid_ za $k$ od 19 do 24, odnosno do 22, a u klasi _wrong_ za 13 od 28 vrednosti $k$. Pri tumačenju treba imati u vidu i da FFN ima 1,5 puta više težina od attention-a (9,4 prema 6,3 miliona po sloju).

*Na svim pozicijama FFN menja više tokena.* Token odgovora je samo jedna pozicija po zadatku, pa su zaključci o njemu osetljivi na mali uzorak. @fig:tokens[Slika] zato prikazuje udeo promenjenih najverovatnijih tokena na svih 39 278 generisanih pozicija.

#figure(
  placement: auto,
  image("figures/token_changes.png", width: 78%),
  caption: [GSM8K: udeo generisanih pozicija na kojima kvantizacija na 4 bita od sloja $k$ menja najverovatniji token, za sve klase zajedno.],
) <fig:tokens>

Ovde je slika jasnija: FFN menja više tokena od attention-a pri svakom $k$. Pri $k = 0$ to je 9,4 % prema 8,5 %, pri $k = 9$ su skoro jednaki (7,3 % prema 7,2 %), a pri $k = 27$ razlika je najveća, 2,8 % prema 0,7 %. Kvantizacija samo poslednjeg FFN-a dakle menja više od četiri puta više tokena nego kvantizacija samo poslednjeg attention-a.

*Nijedan odgovor ne ostaje netaknut.* Pri kvantizaciji svih slojeva u svakom od 200 odgovora menja se bar jedan token, a medijana je 16 tokena po odgovoru za attention i 17 za FFN. Promene su češće na početku odgovora: na prvih 32 pozicije menja se 13,0 % tokena za attention i 11,6 % za FFN, a na pozicijama 192 do 223 samo 5,5 % i 7,8 %. Moguće objašnjenje je da je početak slobodniji po formulaciji, a da kasniji tekst više određuje ono što je već napisano. Kako perturbovani model ovde čita tekst referentnog, promenjen token se ne prenosi dalje. Pri samostalnom generisanju bi svaka takva promena mogla da skrene ostatak odgovora.

== Ubrizgavanje pojedinačnih grešaka <sec:faults>

Prethodni eksperimenti menjaju ceo blok ili ceo sloj. Ovde se kvari samo jedno mesto u jednom prolazu, pa se vidi koje su vrste grešaka opasne i gde. @tab:faults[Tabela] daje rezultate po vrsti greške.

#figure(
  placement: auto,
  table(
    columns: (1.7fr, 1fr, 1fr, 1.1fr, 1.1fr),
    align: (left, right, right, right, right),
    table.header[*Vrsta greške*][*Promene, float32*][*Promene, bfloat16*][*Rel. greška, float32*][*Rel. greška, bfloat16*],
    [preokret bita mantise], [0], [0], [$"4,2" dot 10^(-6)$], [$"1,2" dot 10^(-2)$],
    [zaokruživanje, 6 bita], [0], [0], [$"1,2" dot 10^(-4)$], [$"1,3" dot 10^(-2)$],
    [šum 1 %], [0], [0], [$"1,8" dot 10^(-4)$], [$"1,3" dot 10^(-2)$],
    [zaokruživanje, 4 bita], [0], [0], [$"5,0" dot 10^(-4)$], [$"1,3" dot 10^(-2)$],
    [šum 10 %], [0], [0], [$"1,8" dot 10^(-3)$], [$"1,4" dot 10^(-2)$],
    [zaokruživanje, 2 bita], [0], [0], [$"1,9" dot 10^(-3)$], [$"1,4" dot 10^(-2)$],
    [gubitak izlaza], [14 (0,9 %)], [14 (0,9 %)], [$"2,9" dot 10^(-2)$], [$"3,3" dot 10^(-2)$],
    [preokret bita eksponenta], [368 (24,8 %)], [367 (24,7 %)], [$"2,9" dot 10^(-3)$], [$"1,5" dot 10^(-2)$],
  ),
  caption: [Ubrizgane greške po vrsti, 1 486 mesta po vrsti i preciznosti: broj prolaza u kojima se menja odgovor i medijana relativne greške logita u odnosu na čist prolaz iste preciznosti.],
) <tab:faults>

*Male greške ne menjaju odgovor.* Nijedna greška šuma, zaokruživanja ili preokreta u mantisi ne menja odgovor, ni u jednoj preciznosti, čak ni kada se izlaz zaokruži na samo dva značajna bita. U float32 verovatnoća tačnog odgovora pri tim greškama nikada ne pada ispod 0,893.

*Opasan je preokret u eksponentu.* Preokret najvišeg bita eksponenta može jednu vrednost da promeni za oko 38 redova veličine. Odgovor se tada menja u četvrtini slučajeva, a u 178 od 368 slučajeva u float32 logiti više nisu konačni brojevi. Takva greška se lako otkriva proverom konačnosti, ali preostalih 190 daje ispravno formiran, a pogrešan odgovor. Osetljivost zavisi od mesta (@tab:sites[tabela]). Najosetljiviji su izlazi normalizacija i vrednosti (V) u attention-u. Kod upita i ključeva svaka promena odgovora prati i pojavu nekonačnih logita.

#figure(
  placement: auto,
  table(
    columns: (auto, auto, auto, auto),
    align: (left, right, right, right),
    table.header[*Mesto greške*][*Broj mesta*][*Promenjen odgovor*][*Od toga nekonačni logiti*],
    [normalizacija pre FFN-a], [28], [24 (86 %)], [24],
    [normalizacija pre attention-a], [28], [21 (75 %)], [3],
    [vrednosti, V], [224], [168 (75 %)], [28],
    [doprinos FFN-a], [28], [5 (18 %)], [4],
    [upiti, Q], [448], [64 (14 %)], [64],
    [doprinos attention-a], [28], [4 (14 %)], [3],
    [ključevi, K], [224], [31 (14 %)], [31],
    [izlaz jedne glave], [448], [48 (11 %)], [20],
    [skriveni sloj FFN-a], [28], [2 (7 %)], [1],
  ),
  caption: [Preokret najvišeg bita eksponenta po mestu, float32. Izostavljeni su ulaz (promenjen odgovor) i završna normalizacija (nepromenjen), sa po jednim mestom.],
) <tab:sites>

*Gubitak izlaza je opasan uglavnom na početku mreže.* Svih 14 promena odgovora usled gubitka izlaza nastaje u slojevima 0 do 2, na ulazu ili na završnoj normalizaciji. U slojevima 3 do 27 može da se izgubi ceo doprinos attention-a ili ceo doprinos FFN-a jednog sloja, a da odgovor na ovom promptu ostane isti. To je u skladu sa slikom rezidualnog toka kao zajedničkog kanala: kada jedan sloj ne upiše ništa, ostali doprinosi ostaju u toku.

*Rane greške daju pogrešan odgovor, a kasne pre nekonačne logite.* @fig:layers[Slika] poredi mesto na kojem se odgovor formira sa slojem u koji je greška ubrizgana. Kada se rezidualni tok čistog modela pročita tehnikom _logit lens_, token _Paris_ je posle sloja 14 tek na 2 207. mestu, posle sloja 18 na 40, a od sloja 20 prvi put na prvom, sa verovatnoćom 0,40. U slojevima 23 do 25 privremeno pada na drugo ili treće mesto, pa se vraća i završava sa 0,946. Preokret u eksponentu u slojevima 0 do 17 daje pogrešan odgovor sa konačnim logitima 170 puta, a u slojevima 18 do 27 samo 19 puta. Prelaz se dakle poklapa sa slojevima u kojima se odgovor formira. Moguće tumačenje je da greška posle tog mesta teže potiskuje odgovor koji je već zapisan u toku, ali jedan prompt nije dovoljan da se to potvrdi.

#figure(
  placement: auto,
  image("figures/layers_answer.png", width: 100%),
  caption: [Levo: verovatnoća tačnog tokena kada se rezidualni tok čistog float32 prolaza pročita posle svakog sloja. Desno: broj promena odgovora posle preokreta najvišeg bita eksponenta, po sloju u koji je greška ubrizgana.],
) <fig:layers>

*Odnos grešaka izdvaja sve opasne greške.* U bfloat16 seriji odgovor se menja 381 put. U svakom od tih slučajeva odnos grešaka na logitima je veći od 1,5 ili logiti nisu konačni, pa prag iz rada Ekka @gu2026ekka ovde ne propušta nijednu štetnu grešku (@tab:ratio[tabela]). Prag nije besplatan: prelazi ga i 530 od 8 916 grešaka šuma, zaokruživanja i mantise (5,9 %), kao i većina gubitaka izlaza, iako se odgovor ne menja. Odnos grešaka zato dobro služi kao upozorenje da nešto nije u redu, ali ne i kao mera da li je odgovor pogrešan.

#figure(
  placement: auto,
  table(
    columns: (1.6fr, 1fr, 1fr, 1fr, 1fr),
    align: (left, right, right, right, right),
    table.header[*Vrsta greške*][*Medijana $R$*][*$R > "1,5"$*][*Nekonačni*][*Promenjen odgovor*],
    [preokret bita mantise], [1,08], [48], [0], [0],
    [zaokruživanje, 6 bita], [1,11], [34], [0], [0],
    [šum 1 %], [1,11], [60], [0], [0],
    [zaokruživanje, 4 bita], [1,13], [54], [0], [0],
    [šum 10 %], [1,16], [162], [0], [0],
    [zaokruživanje, 2 bita], [1,17], [172], [0], [0],
    [gubitak izlaza], [2,95], [1 307], [0], [14],
    [preokret bita eksponenta], [1,21], [453], [178], [367],
  ),
  caption: [Odnos grešaka $R$ na logitima u bfloat16 seriji, 1 486 grešaka po vrsti. Medijana i broj prelazaka praga računaju se samo nad konačnim vrednostima.],
) <tab:ratio>

*U bfloat16 konačna greška ne zavisi od veličine početne.* @fig:faults[Slika] prati greške ubrizgane u sloj 7. U float32 greške zadržavaju međusobni odnos: šum od 10 % ostaje oko deset puta veći od šuma od 1 % kroz celu mrežu, a obe krive uglavnom opadaju. U bfloat16 se šum od 10 %, šum od 1 % i preokret jednog bita mantise do poslednjeg sloja izjednače na oko 0,02, iako se u float32 razlikuju i više od sto puta. Najverovatnije objašnjenje je da i najmanja promena izmeni neka zaokruživanja, a da se ta razlika u narednim slojevima umnožava dok ne dostigne nivo same preciznosti. Greška ispod tog nivoa se u bfloat16 po veličini odstupanja na izlazu ne može razlikovati od bilo koje druge.

#figure(
  placement: auto,
  image("figures/fault_propagation.png", width: 100%),
  caption: [Relativna greška rezidualnog toka posle greške ubrizgane u sloj 7, u odnosu na čist prolaz iste preciznosti. Medijana preko svih mesta u sloju, logaritamska skala.],
) <fig:faults>

// ---------------------------------------------------------------- 7. diskusija
= Diskusija

*Kako se greška širi (RQ1).* Model grešku niti briše niti neograničeno pojačava. Apsolutna greška unetog baga raste, ali norma rezidualnog toka raste brže, pa relativna opada. Zbog toga sama relativna greška može da zavara: njen pad ne znači da je greška ispravljena. Ubrizgavanje grešaka pokazuje da ishod zavisi i od preciznosti: u float32 mala greška ostaje mala, a u bfloat16 naraste do nivoa šuma zaokruživanja, bez obzira na to koliko je mala bila na početku.

*Attention i FFN (RQ2).* Polazna hipoteza bila je da je attention opasniji, jer prenosi greške između tokena. Prenos se neposredno vidi u eksperimentu sa uklonjenom maskom, ali iz njega ne sledi da je kvantizacija attention-a štetnija. Na skupu GSM8K FFN uglavnom više pomera izlaz, a na kratkim promptovima attention ima veću medijanu KL-a na poslednjem tokenu (0,58 prema 0,32), pri čemu se odnos menja od prompta do prompta. Hipoteza u jednostavnom obliku dakle nije potvrđena. Merenje doprinosa pokazuje i zašto: greška FFN-a već u sledećem sloju prelazi u attention, iako njegove težine nisu menjane, pa podela na blok koji prenosi i blok koji ne prenosi grešku važi samo unutar jednog sloja. Kada se posmatraju sve generisane pozicije, FFN menja više tokena pri svakom $k$.

*Veza sa marginom (RQ3).* Najjasniji nalaz je da je greška na izlazu povezana sa sigurnošću modela. Odgovor se menja samo u zadacima sa malom marginom, a raspodela se pomera i kod ostalih. Merenje same tačnosti na testu zato potcenjuje uticaj perturbacije, a KL na poziciji odgovora je osetljivija mera. Ista kvantizacija koja menja 4 ili 5 odgovora od 200 menja 8 do 9 % svih generisanih tokena. Isto važi i za ubrizgane greške: na promptu sa velikom marginom odgovor menjaju samo greške koje jednu vrednost promene za mnogo redova veličine ili uklone doprinos iz prvih slojeva.

*Ograničenja.*

- Simulirana kvantizacija prenosi brojčanu grešku, ali ne i ponašanje pravog kernela, na primer redosled akumulacije.
- Koristi se jedan mali model (Qwen3-0.6B), pa se rezultati ne mogu direktno preneti na veće modele.
- Perturbovani model čita odgovor referentnog modela, pa se ne meri kako se greške gomilaju kroz autoregresivno dekodiranje.
- Osa $k$ meša položaj sloja sa brojem kvantizovanih slojeva. Čist uticaj položaja zahtevao bi kvantizaciju samo sloja $k$, što u planu nije predviđeno.
- Klase su definisane marginom, pa je razlika KL-a između klasa delom posledica same definicije.
- Propagacija po slojevima merena je na samo pet kratkih promptova, pa su te vrednosti ilustrativne, a ne statistički pouzdane.
- Bagovi su ispitani samo u sloju 14, a odnos grešaka iz @eq:ratio[jednačine] prikazan je samo za ubrizgane greške.
- Ubrizgavanje grešaka je rađeno na jednom promptu na koji model odgovara sa velikom sigurnošću. Na promptu sa manjom marginom i manje greške bi mogle da promene odgovor. Preokret bita ispitan je na jednom nasumičnom elementu po mestu.
- Klase imaju oko 36 zadataka, pa su krive šumovite, a rezultati su dobijeni sa jednim semenom i jednim uzorkom.
- Veličina batch-a i tip GPU-a mogu da promene numeriku @yuan2025understanding. Rezultati u radu su dobijeni sa batch-om 8 na jednoj kartici, pa se ne očekuje bitovna jednakost sa pokretanjem na drugoj konfiguraciji.
- KL na skupu GSM8K izveštava se samo na poziciji odgovora, dok je za sve pozicije prikazan samo udeo promenjenih tokena.

// ---------------------------------------------------------------- 8. zakljucak
= Zaključak

U radu je predstavljen alat KEP za praćenje propagacije numeričkih grešaka kroz slojeve Transformer modela, sa odvojenim praćenjem attention-a i FFN-a. Merenja su ponovljiva do poslednjeg bita pod istom konfiguracijom. Greška uneta u jedan sloj apsolutno raste oko pet puta do kraja mreže, dok njena relativna vrednost opada približno na polovinu, jer rezidualni tok raste brže. Kvantizacija na 4 bita retko menja token odgovora na skupu GSM8K, i to samo kada je margina mala, ali pomera raspodelu na izlazu, za dva do tri reda veličine više kod nesigurnih nego kod sigurnih odgovora. Greška jednog bloka već u narednom sloju prelazi u drugi, čije težine nisu menjane. Kvantizacija FFN-a menja više tokena od kvantizacije attention-a pri svakom početnom sloju, ali na samom tokenu odgovora odnos zavisi od sloja. Uklonjena kauzalna maska u jednom sloju ostavlja izlaz skoro nepromenjen, što pokazuje da provera samo izlaza nije dovoljna za otkrivanje bagova u kernelima. Među pojedinačnim greškama opasan je pre svega preokret najvišeg bita eksponenta, dok šum i zaokruživanje na ispitanom promptu nikada ne menjaju odgovor. Odnos grešaka sa pragom 1,5, uz proveru konačnosti logita, izdvojio je sve greške koje su promenile odgovor, uz oko 6 % upozorenja kod malih i bezopasnih grešaka.

Budući rad obuhvata ubrizgavanje grešaka na više promptova sa različitim marginama, kvantizaciju samo jednog sloja radi odvajanja položaja od broja slojeva, poređenje sa istim brojem kvantizovanih težina u attention-u i FFN-u, veći broj promptova, prave kernele (CUDA ili Triton) umesto simulacije, veće modele i autoregresivno dekodiranje sa perturbovanim modelom.

#bibliography(("refs.bib", "refs_extra.bib"), title: [Literatura], style: "ieee", full: false)
