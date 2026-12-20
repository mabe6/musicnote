# BABFT Note Studio

Edytor piosenek pod Build A Boat For Treasure w stylu Note Block Studio: jedna kolumna to jeden tick gry (0,01 s przy 100 %), 25 rzędów to 25 nut gry. Siatka zaczyna się od 0,05 s, bo wcześniej gra nic nie zagra.

```powershell
py studio.py
```

Można od razu otworzyć plik: `py studio.py "piosenka.mid"` (albo `.nbs`). Wszystkie skróty są też w menu **Help → Controls**.

## Obsługa

| Co | Jak |
|---|---|
| Dodać nutę | klik w pustą kratkę (klawisz z lewej: tylko odsłuch, świeci na żółto, dopóki gra); ponowny klik w nutę, która jeszcze gra, wycisza ją, a usunięta nuta milknie od razu |
| Dźwięki jak w grze | blok nuty wybrzmiewa do końca, nawet gdy zagra znowu; dźwięk z gry, który zagra znowu, ucina swój poprzedni (jeden blok na instrument i rząd). Głośności z MIDI studio nie bierze: każda nuta gra tak samo |
| Usunąć | prawy przycisk (można przeciągnąć), Delete usuwa zaznaczone |
| Menu nut | prawy klik w pustą kratkę: wklej tutaj, kopiuj, wytnij, usuń, zaznacz wszystko / stąd dalej / do tego miejsca |
| Zaznaczyć | przeciągnij po pustym miejscu, Shift dodaje, Ctrl+A wszystko, Ctrl+I odwraca, Ctrl+E od znacznika do końca, Esc nic (i pauza) |
| Przesunąć | przeciągnij zaznaczone albo strzałki (Shift: 10 kolumn / oktawa) |
| Rozciągnąć, ścisnąć | menu Edit → Stretch ×2 / Squeeze ×½ (liczone od pierwszej zaznaczonej) |
| Kopiuj, wytnij, wklej | Ctrl+C / X / V (wkleja pod myszą, a gdy mysz jest poza siatką: od znacznika) |
| Grać, pauza | spacja albo ▶ / ⏸, od zielonego znacznika |
| Stop | ■ albo Enter (zatrzymuje i wraca na początek) |
| Cofnąć / przewinąć | przytrzymaj ⏪ / ⏩ jak w Note Block Studio (krótki klik przesuwa o tyle, ile trzymałeś): znacznik jedzie w tempie piosenki i słychać mijane nuty; w trakcie grania ⏩ jest 2× szybszy, ⏪ cofa w tempie piosenki, a po puszczeniu gra dalej |
| Na początek / na koniec | Home / End |
| Znacznik | klik na linijce czasu; strzałki, gdy nic nie jest zaznaczone |
| Odcinek i pętla | przeciągnij po linijce, żeby zaznaczyć odcinek: spacja gra tylko jego; z **Loop** w kółko. Prawy klik na linijce: zaznacz nuty / usuń odcinek |
| Widok | kółko przewija, Ctrl+kółko przybliża, środkowy przycisk przesuwa; View → Follow playback wyłącza gonienie za odtwarzaniem |
| Instrument | lista „Instrument” albo klawisze 1–9; Ctrl+Shift+I daje go zaznaczonym nutom; środkowy klik na nucie bierze jej instrument |
| Cofnij, ponów | Ctrl+Z / Ctrl+Y |
| Ostatnie pliki, eksport | File → Recent songs; File → Export audio (WAV) |

„Snap” to co ile kolumn przyciągają się nowe i przesuwane nuty. Zmiany zrobione w trakcie grania słychać od razu.

## Bloki szybkości

Jak „Tempo Changer” w Note Block Studio. Klik w pasek **speed** (albo **Speed block** / Ctrl+T przy znaczniku) ustawia szybkość od tej kolumny: 100 % to 0,01 s na kolumnę, 50 % dwa razy wolniej, 200 % dwa razy szybciej. Klik w blok zmienia go, przeciągnięcie przesuwa, prawy przycisk usuwa. Linijka i licznik pokazują prawdziwe sekundy. W `.nbs` zapisują się jako zwykłe bloki Tempo Changer, które makro już rozumie.

Gra nie zagra nic gęściej niż co 0,01 s, więc powyżej 100 % sąsiednie kolumny mogą się zlać; dolny pasek to pokazuje.

## Rozgałęzienia

Każdy delay odpala ostatni wcześniejszy o co najmniej 0,05 s, więc nuty mogą być co 0,01 s. „Delay table” jest do budowania ręcznie: mówi, który delay czym odpalić. Delaye muzyczne ustaw w trybie **Legacy**. Makro ma własną tabelę (**Show delay table**) i własne numery delayów.

**Jet** (`random jetsound`) gra tyle, ile jest zasilany, więc każda jego nuta ma długość (0,05–10 s, nowa: 1 s): pasek na siatce, którego koniec przeciągasz myszką (co kolumnę, czyli 0,01 s przy 100 %). Studio gra go dokładnie tak długo (dłuższy niż nagranie idzie w kółko; czy gra robi tak samo, jeszcze nie sprawdzone). W grze jet dostaje własny delay w trybie **zwykłym** (nie Legacy) o wartości równej długości, odpalony długość wcześniej: włącza się po swojej wartości i tyle samo trzyma. „Delay table” oznacza go „NORMAL mode”. Makro 3.1 jety pomija, więc na razie buduje się je ręcznie. Długość jest w pliku .nbs w polu „fine pitch” nuty jetu.

Makro [musicnote](https://github.com/mabe6/musicnote) 3.1 buduje zapisany plik. Dolny pasek mówi, co w nim wybrać:

- **„the macro builds it 1:1”**: nuty są co najmniej 0,05 s od siebie, każdy wybór **Chain** gra dokładnie jak studio.
- **„in the macro choose "0.01 s notes"”**: są nuty bliżej siebie. Z tym wyborem makro też gra dokładnie jak studio (Make Song samo robi rozgałęzienia); **Normal** rozsuwa je do 0,05 s, więc gęsta piosenka się spóźnia (Rush E o 85 s).
- **„game sounds (the macro leaves them out for now)”**: dźwięków z gry i jetów makro na razie nie buduje, reszta piosenki gra normalnie.

Sprawdzone 20.12.2026 na 157 piosenkach (156 MIDI i 1 .nbs): plan makra z **0.01 s notes**, także z **Repeats**, daje każdą nutę w tej samej setnej sekundy co studio.

## Dźwięki

- Nuta z gry: nagrania do `../midi2nbs/sounds` (nazwy jak w makrze, np. `F#12.wav`). Bez nich gra harfa z Note Block Studio (gdy `NBS_DIR` w `../midi2nbs/preview.py` to jego folder), a bez niej zwykły ton. W repozytorium musicnote nagrań z gry nie ma, exe ma je w środku.
- Inne instrumenty: po jednym folderze w `sounds/` (opis w `sounds/README.txt`). Menu **Sounds → Open the sounds folder**, potem **Reload sounds**. Nazwa folderu bez liter takich jak ł, č czy japońskie: makro 3.1 nie otworzy piosenki z takim dźwiękiem (studio mówi o tym przy zapisie).

W grze blok nuty gra 25 wysokości, a dźwięk z gry jest osobnym przedmiotem (jeden na dźwięk i rząd, bez zmiany wysokości). Makro 3.1 takie dźwięki pomija.

## Import MIDI

Jak w Note Block Studio, przed otwarciem MIDI pokazuje się okno:

- **Instruments:** każdy instrument z pliku (kanał i patch, np. „Electric Bass (finger)”) dostaje instrument studia albo **Ignore** (pominięty) oraz przesunięcie o oktawy.
- **Percussion:** każdy bęben (np. „Snare Drum 1”) dostaje instrument i jeden stały klawisz albo **Ignore**.
- Opcje u góry, jak w Note Block Studio:
  - **Remove silent parts at beginning** (włączone): cisza przed pierwszą nutą znika, cała piosenka przesuwa się razem, odstępy zostają.
  - **Game sounds where they fit** (wyłączone, bo makro 3.1 pomija dźwięki z gry): każdy instrument to blok nuty; cała piosenka przesuwa się razem o tyle oktaw, żeby jak najwięcej nut zmieściło się w 25 nutach gry (partie nie są przesuwane osobno, żeby akompaniament nie wszedł nad melodię), a instrumenty bez melodii (np. Gunshot, Woodblock, Taiko) dostają dźwięk z gry. Wyłączone: same bloki nut. Perkusja zawsze pominięta: żaden dźwięk z gry nie przypomina bębna (pomiar względem bębnów General MIDI z Windows: stopa brzmi przy 60–80 Hz i milknie po 0,1 s, najniższy dźwięk z gry jest przy 150 Hz i dzwoni 0,4–0,9 s; hi-hat ma 8–9 kHz, najjaśniejszy dźwięk z gry 4 kHz). Dźwięk z gry dla bębna można wybrać ręcznie.
  - **Melody on top** (włączone): melodia nad resztą. Melodia to ścieżki MIDI, które w co najmniej 70 % swoich chwil mają najwyższą nutę piosenki; z nich w każdej chwili zostaje najwyższa nuta, na jednym bloku. Reszta nut bloku zostaje pod brzmiącą jeszcze nutą melodii (o oktawę niżej albo wypada), najwyżej 2 naraz: najniższa i najwyższa. Bez tego w Erice melodia (2–5 nut na sekundę) ginęła pod akordami i basem przeniesionym w górę (15 nut na sekundę), bo w grze każda nuta jest tak samo głośna i brzmi 1,7 s.
  - **Reduce notes** (wyłączone): ta sama nuta w tym samym momencie to jeden blok (także przy **Keep all**), a powtórzenie do 0,02 s po poprzedniej wypada. Gra mniej ucina. W otwartej piosence to samo robi **Edit → Reduce notes** (na zaznaczeniu albo na całości, Ctrl+Z cofa).
  - **Limit notes at once** (wyłączone): gra ucina dźwięki, gdy naraz brzmi ich za dużo (każdy ok. 1,7 s): trochę w wielu piosenkach (to nie szkodzi), a w Rush E tak, że nie słychać muzyki. Z tą opcją naraz brzmi najwyżej 70 dźwięków, a jeden akord ma najwyżej 12 nut (do 12 brzmi jeszcze dobrze); nadmiarowe nuty wypadają (zostaje najwyższa, najniższa, potem od góry). Ile wypada przy pozostałych opcjach domyślnych (20.12): Rush E 62 %, ROUND AND ROUND 12 %, Believer 6 %, Universal Collapse 1 nuta, Erika, Megalovania, Song of Storms nic. Podwójna nuta (**Keep all**) traci tylko te bloki, które się nie mieszczą.
  - **Same key at the same time** (nuta, która po zmieszczeniu w 25 nutach trafia na inną). Z **Melody on top** bloki nut są już po jednym, więc ten wybór działa wtedy tylko na dźwięki z gry i bębny:
    - **Merge**: łączy się z nią (najmniej bloków);
    - **Move an octave**: idzie o oktawę wyżej lub niżej, jeśli tam jest wolne; gdy nie ma wolnej, łączy się;
    - **Keep all**: nic się nie łączy, nuty są tylko przesunięte o oktawy do 25 nut gry. Podwójna nuta to jeden blok więcej (na nucie „×2”, gra głośniej, w pliku jest dwa razy, makro buduje ją na dwóch blokach). Raport mówi, ile bloków jednej nuty naraz trzeba.
- **After import:** linia pod opcjami od razu pokazuje, co wyjdzie: ile nut, w ilu miejscach jest za tłoczno (too crowded) i jak długa jest piosenka. Zmienia się przy każdej zmianie opcji albo tabeli.
- **▶** odtwarza wybrany dźwięk; dopóki gra, przycisk pokazuje **■**, a klik go zatrzymuje. **Use default** wraca do ustawień domyślnych.
- Plik .nbs otwiera się bez łączenia (podwójne nuty zostają, bo makro i tak je zbuduje). Nuty instrumentu, którego studio nie ma, stają się blokami nut (makro by je pominęło); raport mówi ile.

Lista instrumentów to blok nuty i foldery z `sounds/`.

## Autozapis

Co minutę niezapisane zmiany kopiują się do `autosave/` obok programu (każde okno ma tam swój folder). Twój plik nie jest przy tym nadpisywany. Po zapisaniu albo zwykłym zamknięciu kopia znika. Jeśli program zamknie się inaczej (awaria, zamknięty terminal, wyłączony komputer), następne uruchomienie zapyta, czy otworzyć kopię; „Nie” zapyta znowu następnym razem, jak w Note Block Studio.

## Czego nie ma względem Note Block Studio

- Głośność, stereo i strojenie pojedynczych nut, makra na nich (fade, tremolo…) i warstwy: makro czyta tylko czas i wysokość, więc w grze nic by to nie dało.
- Metronom, takty i BPM: siatka jest w sekundach.
- Granie nut z klawiatury i nagrywanie, klawiatura MIDI.
- Zapisywanie co kilka minut prosto do pliku piosenki (opcja w NBS): tu jest tylko kopia w `autosave/`.
- Eksport do Minecrafta (schematy, data packi): zamiast tego jest „Delay table” i makro.

## Pliki

Zapis to `.nbs` z tempem 100 t/s (tick = kolumna). Otwarty plik nie jest nadpisywany: pierwszy zapis pyta o nazwę. Przy otwieraniu `.nbs` perkusja wypada (w MIDI decyduje okno importu); nuty spoza 25 idą o oktawy, a podwójne (ta sama nuta w tej samej chwili) zostają, każda to jeden blok więcej. Najdłuższa cisza, jaką zmieści plik, to około 11 minut (655 s przy 100 %). `.nbs` w innym tempie niż 100 t/s otwiera się z czasami przeliczonymi na kolumny.

Lista ostatnich plików leży w `recent.json` obok programu.

## Wersja exe

`py build_exe.py` buduje `dist/BABFT Note Studio.exe`: jeden plik, który działa bez Pythona, ffmpeg i innych folderów. W środku są tylko kod i dźwięki (zamienione na WAV). Piosenki, autozapis i `recent.json` tam nie trafiają. Do budowania trzeba pyinstaller, ffmpeg i nagrań nuty z gry w `../midi2nbs/sounds` (bez nich exe się nie zbuduje, bo grałoby zwykły ton).

- Autozapis i lista ostatnich plików są w folderze `BABFT Note Studio data` obok exe.
- Własne dźwięki: **Sounds → Open the sounds folder** kopiuje dźwięki do `BABFT Note Studio data\sounds` i od tej pory exe bierze je stamtąd. Bez ffmpeg czyta tylko 16-bitowe `.wav`.

Potrzebne: numpy, pynbs, sounddevice (dźwięk bez trzasków: zatrzymany albo zmieniony wycisza się przez 10 ms zamiast się urwać) i ffmpeg do dźwięków innych niż 16-bitowy WAV 44,1 kHz (z PATH albo z folderu Note Block Studio, `NBS_DIR`). Testy: `py -m unittest discover`.
