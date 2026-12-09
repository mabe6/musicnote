# musicnote — makro NBS do Build A Boat For Treasure (Roblox)

Python + tkinter (Windows). Czyta .nbs, w grze łączy nuty z delayami (narzędzie 4)
i ustawia czasy delayów (narzędzie 6). Cel: jak najszybciej, ale bez błędów.
Odpowiadaj po polsku. Czasy w sekundach ("85 s"). Tryb: najmniejsza pełna zmiana.

## Pliki i narzędzia
- Kod: musicnote.py. Punkt wyjścia: stuff/music+++/music+++/music___.py (27.08.2026, budowa z Ctrl).
  Duża przebudowa na wzór malarza. Down/Up wypadło; 2 rogi + Skew X/Y wróciły z music+++ (decyzja użytkownika po teście: same 4 rogi nie wystarczały).
- Malarz (wzór mechaniki): E:\WORKSPACE\babft_image_painter — painting.py, checkpoint.py,
  logging_config.py, windows.py, corners.py (4 rogi, refine_corners), README.md, TESTING.md.
- Piosenki: D:\PROGRAMY\Minecraft Note Block Studio\Songs (plik ".nbs" bez nazwy: glob go nie widzi).
- git nie jest w PATH: C:\Users\Mati\AppData\Local\GitHubDesktop\app-3.6.10\resources\app\git\cmd\git.exe
- Python: pynbs jest w 3.13 (py -3.13); w 3.14 po `py -3.14 -m pip install pynbs keyboard`.
  Testy: `py -3.13 -m unittest discover` (test_macro podstawia mysz i klawiaturę).

## Fakty o grze
- Kamera płasko nad siatką delayów; cała siatka i nuty widoczne bez ruszania kamery.
  Overlay: 2 zewnętrzne rogi (lewy górny, prawy dolny), Skew X/Y rozciąga kropki od środka. Punkty łapane F5.
- Delaye i łańcuch stawia użytkownik ręcznie, rzędami od lewej do prawej, wszystkie połączone.
- Liczy się tylko wysokość nuty (klucze 33–57); instrumenty i nuty spoza zakresu pomijamy.
- Narzędzie 4:
  - klik w delay zaznacza go; zwykły klik w kolejny delay ŁĄCZY delaye ze sobą;
  - z wciśniętym Ctrl da się zaznaczać tylko bloki tego samego typu co pierwszy (delaye);
    kliki w inne typy nic nie robią. Po puszczeniu Ctrl klik w nutę łączy ją ze wszystkimi zaznaczonymi;
  - połączenie już połączonej pary je USUWA. Nigdy nie powtarzaj klików na ślepo;
  - klik w trakcie lagu nic nie robi, ALE zgubiony klik w nutę zostawia zaznaczenie,
    a następny zwykły klik w delay połączy zaznaczone delaye z nim.
- Jeden klik w nutę może połączyć dowolnie wiele delayów (brak limitu). Lag po klikach przy wielu
  połączeniach: spadki 10–40 FPS, akceptowalne.
- Lag: klient zwalnia wraz z liczbą połączeń w budowie, serwer przy łączeniu wielu naraz.
- Linie połączeń są niewidoczne/za gęste; brak weryfikacji obrazu i nie zakładaj jej.
- Narzędzie 4: po zaznaczeniu delaya pojawia się przycisk "Unbind block" (lewy górny róg; bez zaznaczonego delaya
  go nie ma). Usuwa wszystko z delaya (nuty i oba połączenia łańcucha) i od razu odznacza go (potwierdził użytkownik
  2026-12-09). Używa go tylko Fix; gdzie indziej nie dodawać bez pytania.
- Zaznaczenie czyści dwukrotne wciśnięcie klawisza narzędzia ("4" wyłącza, "4" włącza; sprawdzone w grze 2026-12-09).
  Zaznaczony delay podświetla połączone z nim sąsiednie delaye. Wszystkie bloki mają prostokątny hitbox.
- Roblox ignoruje klik bez wcześniejszego ruchu myszy (tak samo klik z narzędzia do sterowania komputerem): stąd skok + 1 px tam i z powrotem.
- GUI narzędzi leży zawsze w tym samym miejscu i skaluje się z oknem; makro nie łapie już tych punktów. Zasada
  (pomiar w grze na 8 rozmiarach okna 800-1920 x 599-1009, timing.tool_gui_points, test_timing.ToolGuiTest): GUI gry
  zajmuje okno bez paska Roblox u góry (58 px), więc wysokość GUI = H - 58. "Unbind block" i "Select all"
  (niepotrzebny) to ten sam prostokąt: od x = 2 px, szeroki na 15 % okna, od 10 % do 18 % wysokości GUI.
  Panel właściwości zaczyna się na 20 % wysokości GUI i ma stały rozmiar: pole "Delay time" jest 170 px niżej,
  środek w poziomie 148 px. Sprawdzone tylko na tym komputerze; inny DPI lub układ GUI może to zmienić.
- "Show visuals" (lewy bok): wyłącza linie połączeń; może zmniejszyć lag klienta, NIE sprawdzone.
- Narzędzie 6: wartości 0,05–10 s, krok 0,01; poza zakresem gra zaokrągla (niekorzystnie).
  Wiele bloków z przytrzymanym Shiftem; Shift Lock musi być wyłączony
  (Roblox Settings → Shift Lock Switch: Off).
- Delay: po odpaleniu włącza się po swojej wartości i jest włączony przez czas równy wartości
  (dłużej, jeśli wejście jest przytrzymane). Sygnał w trakcie działania jest ignorowany.
  Kilka wejść działa jak LUB. Połączenia delay→delay można robić w dowolną stronę, pętle działają.
- Bramki logiczne są szybsze od delayów (bez minimum 0,05 s).
- Delay w trybie legacy nie reaguje na przytrzymanie ani na stan włącz/wyłącz, daje tylko puls.
  Użytkownik ustawia tak pierwszy delay, więc generator impulsu z bramek nie jest potrzebny.
- Roblox wyrzuca po 20 min bez wejścia.

## Ustalenia
- Budowa nuta po nucie: dla każdej (nuta, pozycja) Ctrl+klik we wszystkie jej delaye, puść Ctrl,
  klik w nutę, czekanie. Jednostka postępu i logu = partia (nuta, pozycja).
- Czekanie po kliku w nutę = baza + a × delaye_w_partii + b × połączenia_w_budowie.
- Czasy delayów: zaokrąglać czas od początku piosenki (delay_i = zaokr(T_i) − zaokr(T_i−1)),
  przerwy > 10 s dzielić na dodatkowy delay, ticki < 0,05 s: 0,05 i odjąć od następnych.
- Powtórzenia: pole "Repeats" (domyślnie wyłączone), patrz sekcja niżej. Pomysł z łańcuchem-licznikiem odpadł:
  podprogram odpalany z łańcucha nie potrzebuje licznika ani pętli.

## Zasady
- Najpierw test, który zawodzi z właściwego powodu, potem poprawka.
- Żadnych nowych stałych czasowych zmierzonych na jednym komputerze. Czasy ustawia użytkownik albo
  wynikają z FPS (klatka = 1/FPS, domyślnie 30) i współczynników. Domyślne z zapasem.
  W klatkach: przytrzymanie kliku (≥ 1), czekanie przed klikiem, krok wiggle, odstęp kliknięć,
  czekanie po klawiszu narzędzia. W sekundach: lag po nucie, czekanie przed polem wartości i animacja narzędzia 6.
- Makro nie zatrzymuje się samo przez wygląd budowy. Pauza tylko od użytkownika albo gdy dalej
  jest niebezpiecznie (utrata fokusu, ruch okna, Shift Lock). F7 zatrzymuje od razu, bez żadnego kliku po nim.
- Sprawdzanie najwyżej przez najechanie narzędziem w znanych miejscach; zawsze napisz, czego nie wykryje.
- Z malarza przenosimy: _wait()/_check(), pauzę przy ruchu okna, wykrywanie Shift Lock odczytem kursora,
  atomowy zapis (checkpoint.save_state), opcjonalny log (RotatingFileHandler), ruch myszy
  (skok + 1 px w tę i z powrotem bez akceleracji).
  NIE przenosimy: Knob/PaintPace, sprawdzania pikseli, rund napraw.
- Commit i push tylko na gałęzi nie-main (np. claude/affectionate-rubin-rnrdsz). Merge i przebudowa exe
  dopiero po testach użytkownika w grze i na jego prośbę.
- Przy długich testach w grze klikaj co najwyżej co 15 min.

## Stan (2026-12-08)
Pliki: musicnote.py (GUI i wejście), timing.py, guards.py, checkpoint.py, overlay.py (okna nad grą bez fokusu i klików) + test_*.py.
Test w grze (2026-12-08): łączenie delayów z nutami bez błędów, Alt+Tab zatrzymuje poprawnie.
Test w grze (2026-12-09, świat bez połączeń do nut, użytkownik nie ruszał myszy): Make Song od delaya 1: 22/22 kroków
w 223 s, linie idą od nut do delayów (linie widać zawsze: "Show visuals" zaznaczone nie znaczy, że budowa istnieje).
Set Delays od delaya 1: 14 grup, 773 delayów w ~99 s, pole "Delay time" z wyliczonej pozycji; odczyt w grze 14 próbek z
12 z 14 grup zgadza się z planem (0,06 0,22 0,23 0,27 0,78 0,11 0,28 0,12 0,45 0,16 0,17 0,44); grup 0,50 i 0,33 nie czytano.
Fix sprawdzony w grze (2026-12-09) na delayu 77 (3 nuty E10, w środku rzędu): po zaznaczeniu narzędziem 4 podświetla trzy nuty,
linie do nich i sąsiadów 76 i 78; Fix na nienaruszonym delayu dał ten sam obraz; po celowym usunięciu jednego połączenia
(delay 77 → trzecia E10) zostały dwie nuty, a Fix przywrócił trzy (12 klików, ~3 s). Koniec rzędu: delay 720 (A15, E10), po
usunięciu łącza 720 → 721 (początek następnego rzędu, linia przez cały rząd) Fix (10 klików) przywrócił je i obraz jak na starcie.
Pierwszy klik po biegu makra jest połykany: gra nie wykrywa skoku myszy (makro robi skok + 1 px tam i z powrotem), a mój
test klikał po skoku; trzeba kliknąć drugi raz albo dodać mały ruch przed klikiem. Nie sprawdzone: Fix delaya 1 (start ręcznie)
i ostatniego delaya łańcucha, kierunku połączeń
łańcucha (podświetlenie go nie pokazuje), dźwięk piosenki, czy łańcuch nie dostał dodatkowych połączeń (po wcześniejszych
nieudanych biegach użytkownik zresetował świat; przyczyna nieznana, prawdopodobnie zły klawisz narzędzia po moich próbach).
Narzędzie w ręku: klawisz narzędzia PRZEŁĄCZA ("6" przy włączonym 6 je wyłącza). Set Delays zakłada narzędzie 6 w ręku na starcie
(w każdej grupie naciska 6 dwa razy: odznacza i włącza), Make Song narzędzie 4 bez zaznaczenia. Złe narzędzie = klik w próżnię
albo (4 przy Set Delays) łączenie delayów. Przed biegiem w grze sprawdzić ramkę slotu na pasku; tylko oko, makro nic nie czyta.
Okno Claude i jego panel "using your computer" zasłaniają prawą część siatki i kradną klik i fokus: na czas biegu zminimalizować.
Make Song / Set Delays tylko WYBIERAJĄ zadanie (przycisk wciśnięty, "press F6 when ready"); F6 start / pauza,
F7 stop albo anuluj wybór, F5 łapie punkt, F8 kropki i nazwane punkty; status nad grą.
Użytkownik: poprawianie punktów ma być widoczne (✕ przy każdej nucie). Niepotrzebne przyciski
(Undo, Start over, Reset Points), odliczanie, ukryte menu i dźwięk po zakończeniu: nie chce.
"Open tool" domyślnie wyłączone: narzędzie trzyma już użytkownik, makro nie klika 4 / 6 na starcie.
Stan i log: %APPDATA%\BABFT Music Macro, ustawienia zapisywane od razu po zmianie
(zmienna MUSICNOTE_DATA zmienia folder; testy zawsze ustawiają tymczasowy).
Przesunięte okno Roblox przesuwa punkty, zmieniony rozmiar blokuje start.
Delaye numerujemy od 1 do końca (tabela, "Make Song from delay", "Set Delays from delay", Fix); grupy wartości
narzędzia 6 i kroki (batche) Make Song są tylko wewnętrzne, postęp i wznawianie liczy samo makro (id planu = od którego delaya).
Make Song from delay N łączy nuty tylko z delayami od N (wcześniejsze muszą być zbudowane).
Fix (Advanced): numer delaya, F6: delay → Unbind block, poprzedni → delay, delay → następny, delay → każda jego nuta.
Na niedokończonej budowie pyta, czy piosenka jest naprawdę zbudowana. Delay 1: przycisk startu trzeba podłączyć ręcznie.
Fix sprawdzony w grze na delayu 77 i na końcu rzędu 720 (patrz wyżej); delay 1 i ostatni delay łańcucha jeszcze nie.
Punkty łapie F5 tylko dla 2 rogów i nut (GUI narzędzi liczone z okna). "Reset all notes" czyści same nuty;
Reset Points usunięty. Czasy w GUI w ms (stary zapis w s przelicza się przy wczytaniu). Przyciski punktów zaznaczają
się kolorem, nie reliefem (Tk sam zmienia relief przy kliku: wyglądało jak podwójny klik).
## Ustalenia użytkownika 2026-12-09 (kolejność prac)
- TAK: test szybkości, powtórzenia (opcja), kolorowanie delayów. NIE: uproszczenie punktów nut (zostają ręczne F5),
  ostrzeżenie AFK. "Build chain" (łączenie łańcucha) niezrozumiałe dla użytkownika: nie robić bez wyjaśnienia.
- Test szybkości METODĄ UŻYTKOWNIKA: piosenka zbudowana, zmieniamy ustawienia prędkości i puszczamy Make Song jeszcze raz;
  trafiony klik ODŁĄCZA połączenie, więc resztki połączeń do nut = pominięte kliki przy tej prędkości (świat do ręcznego
  resetu). Idziemy od wolniejszych do szybszych, żeby po udanym biegu świat był czysty, a potem znów budujemy.
  Resztki liczę (tylko w moich testach, nie w makrze) pikselami linii w zrzucie z narzędziem 4: czysty świat ~1,2 tys.,
  pełna budowa ~97 tys. px magenty, jedno połączenie ~50 px (pojedynczej resztki nie widać, kilka tak).
  Wyniki 2026-12-09 (Roblox u użytkownika: FPS 113-143, Performance Stats), przebieg usuwania nad zbudowaną piosenką,
  1946 klików: FPS 30 = 223 s, ZERO resztek (budowa 30 + usuwanie 30 dały czysty świat); FPS 40 = 174 s, 4 resztki;
  FPS 45 = 157 s, 2 resztki; FPS 60 = ~110 s, zostało ~25 % połączeń. Wniosek: zostaje 30 (nie ma szybszej wartości bez
  resztek; resztki to pojedyncze pominięte kliki, rozrzucone po różnych partiach, więc nie da się ich "naprawić" jednym
  delayem). Klik = 3 klatki (−1 px, +1 px, przytrzymanie). Klik w 2 klatki (skok 1 px obok celu + jeden ruch +1 px, potem
  przytrzymanie) NIE działa: przy FPS 30 ok. 58 % klików skutecznych: między skokiem a naciśnięciem potrzebne 2 klatki.
  Nie sprawdzone: 35; wyłączone "Show visuals"; przytrzymanie z nakładaniem na następny skok.
- ODKRYCIE 2026-12-09: nuta zaznaczona narzędziem 4 też pokazuje "Unbind block" i podświetla podłączone do niej delaye;
  Unbind na nucie zdejmuje WSZYSTKIE jej połączenia z delayami (nuta nie ma innych). Czyszczenie całej piosenki = 22 nut x
  (klik w nutę + Unbind) = 44 klików zamiast 1946 (w teście 103 s z 3 s czekania po każdym, do skrócenia). To też naprawa
  po nieudanym biegu: zaznaczona nuta pokazuje, które delaye są jeszcze do niej podłączone. Nie zrobione w makrze (nie
  prosił o to; propozycja "Clear song").
- Zaznaczona nuta + zwykły klik w jej podłączony delay NIE zawsze rozłącza (raz zadziałało, raz tylko dodało delay do
  zaznaczenia); pewny sposób: wyczyścić zaznaczenie (4, 4), kliknąć delay, potem nutę.
- Powtórzenia: OPCJA (pole wyboru, domyślnie wyłączona), ma działać wielokrotnie bez przeładowania gry; obawa użytkownika:
  tryb z licznikiem skończy się jednorazowy. Najpierw mały eksperyment w grze (pętla / licznik z kilku delayów), potem kod.
- Kolorowanie delayów (po Set Delays, opcja): kolor = klasa prędkości delaya (szybkie vs wolniejsze, skala log czasu), użyć
  kodu malarza (E:\WORKSPACE\babft_image_painter: strokes.py, geometry.py, DesktopBackend.click / paint_path / enter_rgb), bez
  Knob/PaintPace i bez rund napraw. Narzędzie 3: paleta heksagonalna ~100 kolorów + "More" (pola RGB), położenie lewy bok okna;
  jego pozycje liczyć z okna jak GUI narzędzi 4 i 6 (pomiar na kilku rozmiarach), nie łapać ręcznie.
- Wyłączanie "Show visuals" na czas budowy, jeśli skraca lag (najpierw zmierzyć).
Zostało: 8 (opcje). Powtórzenia i kolorowanie zrobione (sekcje niżej).
## Kolorowanie delayów ("Paint Delays", 2026-12-09)
- Trzecie zadanie obok Make Song / Set Delays: narzędzie 3 w ręku, przycisk, F6. Dla każdej klasy prędkości: klik w
  komórkę palety, potem klik w każdy delay tej klasy (klik z narzędziem 3 maluje blok; sprawdzone w grze na delayu 3).
  Bez pisania RGB i bez sprawdzania obrazu: tylko gotowa paleta (kod malarza do typowania RGB zbędny przy 9 kolorach).
- Kolor zależy od CZASU delaya, nie od piosenki (decyzja użytkownika 2026-12-09: "default 1 i 3"): tabela wierszy
  (górna granica czasu, komórka palety), delay bierze pierwszy wiersz, którego granicy nie przekracza; ostatni wiersz bierze
  resztę. Domyślnie (timing.DEFAULT_COLOURS, granice to wybór, nie pomiar): do 0,10 s czerwony, 0,15 pomarańczowy, 0,25
  żółty, 0,40 zielony, 0,60 cyjan, 1,00 niebieski średni, 2,00 niebieski, 5,00 fiolet, wolniejsze purpura. Poprzednia skala
  względna (min..max piosenki) usunięta. Okno "Colours..." (przy Paint Delays) edytuje tabelę: granica czasu w polu, kolor
  kliknięciem w obrazek palety (timing.PALETTE_COLOURS, kolory komórek odczytane ze zrzutu); tabela zapisuje się w
  settings["paint_colours"], uszkodzona wraca do domyślnej bez utraty punktów; zmiana tabeli zmienia id planu (malowanie
  znów do zrobienia). Postęp i wznawianie jak Set Delays (po kolorze), zawsze od delaya 1.
  Pod tabelą lista "Speeds in this song" (timing.colour_speeds): każda prędkość wczytanej piosenki ze swoim kolorem
  (próbka koloru, czas, liczba delayów), przewijana, odświeża się przy zmianie tabeli i nowej piosence (prośba użytkownika
  2026-12-09: podobne prędkości mogą trafić na granicę i dostać różne kolory; przy narzucie 3 ms 0,11 s staje się 0,10 s
  i leci na czerwono zamiast pomarańczowego: granicę 0,10 w oknie można przesunąć na 0,09 albo 0,12).
- Panel palety (pomiar w grze na 17 rozmiarach okna, 139 z 139 komórek trafionych; współrzędne w kliencie okna gry):
  kwadrat przy lewej krawędzi, bok = max(266, min(0,2·W + 16,2, 0,4·H − 7)), środek pionowy = 0,6·H − 57,5.
  Siatka sześciokątna 13 rzędów po 7…13…7 komórek, wyśrodkowana poziomo, odstęp poziomy 27,4 / 397 boku, pionowy
  20,6 / 397, rząd 0 na 48,3 / 397 od góry panelu. Użyte komórki (rząd, numer w rzędzie): czerwony (6,10), pomarańczowy
  (6,0), żółty (6,1), zielony (3,3), cyjan (2,3), niebieski średni (2,6), niebieski (2,7), fiolet (3,8), purpura (5,10).
- Test w grze 2026-12-09 (okno 1920 x 1009, FPS 30, 773 delayów, 9 klas, ale piosenka używa 8): bieg 91 s z 8 s startu
  (781 klików); odczyt koloru KAŻDEGO delaya ze zrzutu (tylko w moich testach): 773/773 zgodne z klasą; ten sam wynik
  przy starcie z zaznaczonym czerwonym i z fioletowym. Sondą (klik w kolor, zrzut panelu): każdy z 8 klików w paletę
  wybiera właściwy kolor, panel zostaje paletą.
- Pułapka: raz (pierwszy bieg) panel stał jako KOŁO KOLORÓW (Hue/Saturation/Value, przycisk "Less" zamiast "More") i
  kliki w paletę trafiały w koło: delaye wyszły różowe i zielone. Użytkownik na to odpisał "Kolorowanie ja to zrobiłem":
  rozumiem, że panel przełączył sam, więc to nie błąd makra (nie dało się też powtórzyć, kliknięcie w zaznaczony kolor ani
  podwójne go nie otwiera). Makro panelu nie widzi; przy wyborze zadania pisze w logu, że ma być paleta sześciokątów,
  a przy kole kliknąć "Less". "Less" i "More" leżą w tym samym miejscu panelu.
- Test w grze 2026-12-09 nowej tabeli (773 delaye, FPS 30, świat zaczęty od czarnych delayów): 6 kolorów użytych (1 + 407 +
  343 + 16 + 4 + 2 delayów); bieg 1 spauzowany po 30 s (408 pomalowanych, pauza na granicy koloru), bieg 2 wznowił od
  kolejnego koloru (pierwszy klik w żółty) i skończył: 369 klików. Odczyt koloru każdego delaya ze zrzutu (tylko w moich
  testach): zielony, cyjan i niebieski zgodne, pomarańczowy (zielony kanał 185-228) i żółty (231-255) rozdzielone bez
  nakładania; najbliższy-kolor-z-palety myli te dwa, bo światło w grze rozjaśnia pomarańcz.
- Nie sprawdzone: inny DPI i rozmiary okna poza zmierzonymi (wzór sprawdzony na 17).
## Clear Song (2026-12-09)
- Zadanie (Advanced, obok Fix): dla każdego użytego bloku nuty klik w nutę, potem "Unbind block" (zdejmuje wszystkie jej
  połączenia z delayami; łańcuch delayów zostaje). 44 kliki zamiast 1946. Czekanie po każdej nucie jak w Make Song
  (baza + a × jej połączenia + b × połączenia jeszcze w budowie), bez nowych stałych. Można powtarzać (nuta bez połączeń
  jest tylko odznaczana); F6 pauzuje między nutami, start zaczyna od początku. Po końcu zapomina postęp Make Song
  (kolejny Make Song bez pytania), po przerwaniu go zostawia i każe wyczyścić zaznaczenie (4, 4) i powtórzyć.
- Pomysł użytkownika ("dobry pomysł"). Wyłączanie "Show visuals" na czas budowy robi sam użytkownik, makro tego nie robi.
- Test w grze 2026-12-09 (piosenka testowa z powtórzeniem, FPS 30): Make Song (22 kliki, 14 s) → linie z nut do delayów
  widać; Clear Song (8 klików: 4 nuty × nuta + Unbind, ~2 s klikania) → linie nut zniknęły, łańcuch delayów został;
  Make Song znowu zbudował to samo (świat gotowy do odsłuchu). Liczenie pikseli magenty (lines.py) tu NIE rozróżnia
  (1643 po budowie, 1590 po czyszczeniu: łańcuch w rzędach też daje magentę), rozstrzygnął zrzut. Nie sprawdzone:
  Clear Song na pełnej piosence (25 nut) i pauza F6 w trakcie.

## Okno (GUI, 2026-12-09)
- Układ od góry w kolejności pracy: podpowiedź klawiszy, ramka "Song and run" (Load NBS, Repeats, Make Song / Set Delays /
  Paint Delays z postępem, "Colours...", w Advanced pola "start at delay"), log, ramka "Points" (rogi, Columns / Rows /
  Skew, "Show Points", nuty z ✕), "Settings", w Advanced ramki: czekanie po nucie, Set Delays (narzędzie 6), Repair
  (Delay no. + "Fix delay", "Clear Song", "Show delay table"). Nazwy zmienione na opisowe (np. "Lowest FPS in game",
  "Press tool key (4 / 6) at start", "Wait for the tool window (ms)"); nazwy zmiennych kodu bez zmian.
- Okno "Colours..." jest oknem podrzędnym głównego (transient) i otwiera się na nim: główne okno z "Always on top" zasłaniało
  zwykłe okno otwarte później (zgłoszenie użytkownika).

## Powtórzenia ("Repeats", 2026-12-09)
- Wybór użytkownika: "po przycisku", po doprecyzowaniu: AUTOMAT z łańcucha (bez ręcznego przycisku, bez pętli i licznika).
  Powtarzany fragment stoi w świecie raz (na końcu siatki, nie łączy się z niczym dalej); każde jego wystąpienie
  w piosence zastępuje jeden delay przerwy (wartość = czas fragmentu, kilka delayów w linii, gdy > 10 s), a delay TUŻ PRZED
  wystąpieniem odpala dodatkowo pierwszy delay fragmentu. Czasy komórek się nie zmieniają: każda nuta gra w tej samej
  sekundzie co w prostym łańcuchu (test_timing.FoldRepeatsTest). Opiera się na faktach z "Fakty o grze": kilka wejść = LUB,
  delay → delay w dowolną stronę, jeden delay odpala wiele.
- Kod: timing.find_repeats (odcinki ≥ REPEAT_MIN = 10 komórek, równe wartością i nutami, bez nakładania, longest first,
  skrót kroczący), timing.fold_repeats, Cell.to (numery odpalanych delayów; None = następny w siatce, () = nic),
  timing.chain_edges (jedyne źródło połączeń delay → delay; używa go Fix), cell_times idzie po połączeniach.
  Powtórzenie od komórki 0 nie jest składane (nic nie odpaliłoby go z łańcucha). Składa się tylko, gdy przerwy kosztują
  mniej delayów niż zastępowane komórki.
- GUI: pole "Repeats" w rzędzie opcji, zapisywane; zmiana planuje wczytaną piosenkę od nowa (nie w trakcie biegu).
  Po wczytaniu raport wypisuje "delay N -> a and b" dla każdej komórki, której łącza różnią się od prostej linii
  (tabela też). Użytkownik stawia łańcuch jak zawsze po kolei, a potem uruchamia Fix na wypisanych delayach (Fix łączy
  dokładnie krawędzie planu, więc usuwa też błędne łącze przez przerwę w linii) albo łączy je ręcznie.
- Wynik na piosence użytkownika (773 delaye): 3 fragmenty (19, 24 i 26 komórek, każdy 2 razy) = 710 delayów, 1757 klików
  zamiast 1946 (~21 s z 223 s). Mała oszczędność: opcja ma sens dla piosenek z dużą liczbą powtórzeń.
- Przygotowanie w grze 2026-12-09 (repeat_test.nbs, 20 delayów w pierwszym rzędzie istniejącej siatki, rozstaw 48 x 17):
  Make Song 14 s (18 połączeń z nutami, 4 kroki), Fix na 10, 20, 2, 7 (po 6 lub 10 klików), Set Delays 15 s (0,25 s na
  18 delayach, 2,50 s na 2). Sprawdzone zaznaczeniem narzędziem 4 (podświetlenie sąsiadów): delay 11 łączy się z 2, 7 i 12
  (nie z 10); delay 10 tylko z 9 (nie z 11); delay 20 tylko z 19 (nie z 21). Fix z dodatkowym łączem działa.
- Prawdziwa piosenka zbudowana w grze 2026-12-09 (plik Desktop\.nbs, tempo 18, Repeats włączone, świat zresetowany przez
  użytkownika: czarne delaye, sam łańcuch w rzędach, nuty bez połączeń): 710 delayów zamiast 773, 3 fragmenty (19, 24, 26
  komórek) po 2 razy; Make Song 1757 klików (204 s z startem), Fix na 10 delayach z listy aplikacji (151, 159, 172, 438, 446,
  459 → po dwa łącza; 641, 660, 686, 710 → bez łącza dalej; 10 klików albo 6), Set Delays 726 klików (103 s). Sprawdzone w
  grze: zaznaczenie narzędziem 4: 151 podświetla 152 i 642, 641 i 710 nie podświetlają następnego; wartości narzędziem 6
  (klik makra + odczyt panelu) zgodne z planem na 12 delayach (1, 2, 152, 160, 641, 642, 660, 661, 686, 687, 700, 710).
  Fix dla 2, 7, 10, 20 byłby potrzebny tylko po piosence testowej (jej resztki w pierwszym rzędzie).
- Pułapka mojego sprawdzania: klik zwykłym narzędziem do sterowania komputerem w prawym dolnym rogu siatki (x > ~950, rzędy
  13-14) narzędziem 6 nie zaznacza (panel pusty), klik makra (skok, -1 px, +1 px, przytrzymanie) zaznacza wszędzie. Odczyt
  wartości robić klikiem makra (harness valprobe), nie ręcznym.
- BŁĄD ze słuchu użytkownika (2026-12-09): po końcu powtórzonego fragmentu linia główna rusza za wcześnie. Przyczyna: każdy
  delay, przez który przechodzi sygnał, trwa w grze o ok. 3 ms dłużej niż jego wartość; fragment z n komórek to n takich
  skoków, a przerwa, która go zastępuje, tylko jeden (czasy "nominalne" w test_timing były równe, więc test tego nie łapał).
  Pomiar (piosenka użytkownika, cała, FPS gry 113-143): zrzuty ekranu w ~37 klatkach/s, początki animacji glifów 23 nut
  (zmiana klatki w ROI każdej nuty, rozdzielczość ~27 ms), każde zagranie dopasowane do planu per wysokość dźwięku; narzut
  (czas widziany minus plan) rośnie o ~0,003 s na delay w linii (2 s po 773 delayach) i po każdym z 6 wystąpień opada
  o 0,03-0,06 s, dokładnie tyle, ile przewiduje model "3 ms na skok" (n-1 skoków mniej), a nie model prostego łańcucha.
  Poprawka 1: timing.pause_values(czas, n komórek, hop_ms) = czas + (n - delaye przerwy) x hop_ms (zaokrąglone do 0,01 s,
  jeszcze jeden delay, gdy dodatek przekroczy 10 s). Nagranie po niej (ten sam pomiar): czas widziany idzie za planem
  prostego łańcucha z dokładnością do ±0,02 s przy wszystkich 6 powtórzeniach, skoku nie ma.
  Poprawka 2 (użytkownik: "jest lepiej, ale super by było idealnie"): ten sam narzut zostawał w całym łańcuchu (piosenka
  kończyła się o 2,3 s za późno, tempo ~1,8 % wolniejsze). timing.plan_chain(..., hop_ms) odejmuje od zaokrąglanego czasu
  liczbę delayów x hop_ms (każda część przerwy > 10 s to osobny delay; minimum 5 cs zostaje). Odejmowanie przesuwa
  zaokrąglenia, więc ten sam fragment ma w dwóch miejscach wartości różne o 1 cs i find_repeats gubił fragmenty (721
  komórek zamiast 710): fold_repeats(..., same_as=plan bez narzutu) szuka powtórzeń po planie bez narzutu, a wartości
  bierze ze skompensowanego (przerwa = własne komórki wystąpienia + (n - delaye przerwy) x hop_ms). Struktura (komórki,
  nuty, linki) piosenki użytkownika jest taka sama jak bez narzutu, więc po zmianie wystarczy Set Delays od delaya 1
  (zmienia się 201 z 710 wartości; przerwy wychodzą 3,22 / 4,00 / 4,00 jak bez narzutu, bo skrócenie komórek fragmentu
  i dodatek się znoszą).
  Pole "Game adds to every delay (ms)" w Advanced ("Song timing", domyślnie 3,0, zapisywane pod "hop_ms", zmiana planuje
  piosenkę od nowa, nie w trakcie biegu; 0 = bez kompensacji, jak przedtem). 3 ms to pomiar na jednym komputerze:
  stała do dostrojenia, nie prawo gry. Nie dało się rozstrzygnąć, czy narzut zależy od wartości delaya (modele "stały",
  "do 1/60 s" i "proporcjonalny" dają ten sam błąd 0,077 s; regresja per wartość jest współliniowa).
  Wynik w grze 2026-12-09 (cała piosenka, Set Delays od 1, nagranie 175 s): czas widziany minus plan to 0,00 s na początku
  i -0,02 do -0,09 s na końcu (było do +2,3 s), bez skoków przy powtórzeniach; mały ujemny dryf (~-0,1 ms na delay)
  znaczy, że ~2,9 ms byłoby dokładniejsze. Rozdzielczość pomiaru ~0,03 s: słuch ocenia użytkownik. Przy tempie, w którym
  tick jest krótszy niż 5 cs + narzut, minimum delaya i tak spóźni piosenkę (tego nie da się nadrobić).
- NIE sprawdzone w grze: czy fragment gra drugi raz bez przeładowania gry i w tej samej sekundzie (sprawdzi użytkownik na
  słuch); tryb legacy delaya 1 (panel pokazuje Legacy zaznaczone na delayach 1, 2 i 152). Zmiana pola Cell zmienia id planu, więc zapisany postęp sprzed tej wersji przepada
  (numer "from delay" wpisać ręcznie).

## Plan (każdy krok: test → poprawka)
0. Klon mabe6/musicnote do E:\WORKSPACE\musicnote, music___.py → musicnote.py na gałęzi, commit bez zmian.
1. timing.py (bez windll/keyboard): plan partii z NBS, czasy delayów (zaokrąglanie od początku, limity),
   grupy narzędzia 6, czas czekania, tick ↔ czas w piosence.
2. GUI: FPS i współczynniki zamiast stałych; 4 rogi z malarza; usunąć skew i Down/Up.
3. _wait ze strażnikami; usunąć klik w delay 0 przy odliczaniu; przytrzymanie kliku ≥ 1 klatka; F7 od razu.
4. Log partii (nuta, pozycja, delaye, połączenia w budowie, użyte i faktyczne czasy) i grup narzędzia 6;
   wyszukanie po czasie w piosence (np. 85 s), w których partiach są nuty tego ticka.
5. Zapis postępu po kliku w nutę; wznawianie od partii. Pauza w trakcie zaznaczania: wyczyścić
   zaznaczenie i powtórzyć partię. Zaznaczenie czyści "4" dwa razy (sprawdzone w grze 2026-12-09).
6. Narzędzie 6: postęp per grupa, kontrola Shift Lock.
7. Powtórzenia (po testach: impuls przez łańcuch delayów, nuta na krótki impuls).
8. Opcjonalnie: Unbind po teście, przewidywany czas do końca, ostrzeżenie AFK w pauzie.
