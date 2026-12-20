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
- Nuty spoza kluczy 33–57 pomijamy. Wbudowane instrumenty NBS gra blok nuty (liczy się wysokość). Własny instrument
  NBS (poza "Tempo Changer") = przedmiot z gry o tej nazwie (studio tak zapisuje dźwięki z gry); dźwięk nie ma
  wysokości, więc każdy rząd klawisza instrumentu to osobny przedmiot ("door wooden F#12"). Patrz sekcja "Studio".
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
  przerwy > 10 s dzielić na dodatkowy delay. Nuty bliżej niż 0,05 s: rozgałęzienia (sekcja "Studio"); stare
  przesuwanie na 0,05 s i odrabianie na następnych usunięte 2026-12-18.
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
Na niedokończonej budowie pyta, czy piosenka jest naprawdę zbudowana.
Fix przyjmuje listę "1-100,102,103" (2026-12-19, też "2 and 15-24" skopiowane z logu): wszystkie naraz: Ctrl + delaye, jeden
Unbind block, potem łącza i nuty partiami. Po pauzie (F6) lub F7 zaczyna całą listę od nowa (bezpieczne: najpierw odpina). Nie sprawdzone w grze. Delay 1: przycisk startu trzeba podłączyć ręcznie.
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
- Kolor zależy od CZASU delaya: KAŻDY RÓŻNY CZAS MA WŁASNY KOLOR (decyzja użytkownika 2026-12-10: "nikt nie chce mieć tych
  samych delays z innymi czasami w jeden kolor"; wcześniejsza tabela granic czasu "do 0,10 s ..." usunięta). Delaye o czasach 0,10 i 0,11 s dostają dwa
  kolory, choć to ten sam odstęp w nutach, bo zaokrąglenie do setnych daje obie wartości: to normalne i zostaje
  (patrz "Narzut gry": piosenki nie zmieniamy, żeby było mniej kolorów).
  timing.paint_groups(chain) = [(czas w setnych, [komórki])] od najszybszego; timing.time_colours(czasy) daje każdemu
  czasowi komórkę palety: bierze tyle pierwszych komórek z timing.COLOUR_ORDER (kolejność "najdalej od dotychczasowych" w
  CIE Lab dE76, start od najbardziej nasyconego, komórki ciemniejsze niż L 35 na końcu, bo giną na czarnym delayu), a
  przydziela je od najszybszego do najwolniejszego w kolejności tęczy (czerwony, pomarańczowy, żółty, zielony, cyjan,
  niebieski, fiolet, róż; szarości na końcu). Ten sam czas w innej piosence może dostać inny kolor (zależy od liczby czasów).
  Piosenka użytkownika: 16 czasów, najmniejsza różnica kolorów dE 35 (test: do 16 czasów min dE >= 20). Paleta ma 127
  komórek (13 rzędów po 7...13...7); powyżej 127 czasów kolory się powtarzają. Okno "Colours...": lista (próbka koloru, czas, liczba
  delayów) i obrazek palety; klik w wiersz, potem w kolor palety zmienia kolor TEGO czasu (prośba użytkownika 2026-12-10: "jak w
  grze"), "Default colours" czyści wybory. Wybory to słownik czas -> komórka (colour_choice), zapisany w
  settings["paint_colours"] (zapis w starym formacie tabeli albo z komórką spoza palety jest ignorowany); pozostałe czasy
  dostają kolory automatyczne spoza wybranych (time_colours(czasy, wybrane)); zmiana unieważnia postęp malowania (id planu). Postęp i wznawianie jak Set Delays (po kolorze), zawsze
  od delaya 1; log malowania: "colour N: 0.50 s, 2 delays".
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
- (Historia, tabela granic usunięta 2026-12-10; geometria palety niżej nadal obowiązuje.) Test w grze 2026-12-09 nowej tabeli (773 delaye, FPS 30, świat zaczęty od czarnych delayów): 6 kolorów użytych (1 + 407 +
  343 + 16 + 4 + 2 delayów); bieg 1 spauzowany po 30 s (408 pomalowanych, pauza na granicy koloru), bieg 2 wznowił od
  kolejnego koloru (pierwszy klik w żółty) i skończył: 369 klików. Odczyt koloru każdego delaya ze zrzutu (tylko w moich
  testach): zielony, cyjan i niebieski zgodne, pomarańczowy (zielony kanał 185-228) i żółty (231-255) rozdzielone bez
  nakładania; najbliższy-kolor-z-palety myli te dwa, bo światło w grze rozjaśnia pomarańcz.
- Nie sprawdzone: inny DPI i rozmiary okna poza zmierzonymi (wzór sprawdzony na 17).
- Test w grze 2026-12-10 (okno 1920 x 1009, FPS 30, piosenka użytkownika, Repeats włączone, 710 delayów, 16 kolorów z
  timing.time_colours, w tym nigdy wcześniej nieklikane szarości, brązy i róże): bieg 86 s z 8 s startu, 726 klików (16 w
  paletę + 710 w delaye). Odczyt koloru KAŻDEGO delaya ze zrzutu (tylko w moich testach, okno Claude zminimalizowane: bez
  tego zasłania prawą część siatki i delaye wyglądają na czarne): 710/710 najbliżej średniej własnej grupy, 0 czarnych,
  najmniejszy odstęp średnich dwóch grup 69 w RGB. Gra rozjaśnia kolory (zieleń 01fe00 czyta się jako 16 ff 16, pomarańcz
  da8341 jako f1 a0 43), więc porównywać grupy ze sobą, nie z wartością z palety.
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
  "Press tool key (3 / 4 / 6) at start", "Wait for the tool window (ms)"); nazwy zmiennych kodu bez zmian.
- Okno "Colours..." jest oknem podrzędnym głównego (transient) i otwiera się na nim: główne okno z "Always on top" zasłaniało
  zwykłe okno otwarte później (zgłoszenie użytkownika).

- "Notes only" (2026-12-19, prośba użytkownika; teraz zawsze włączone, patrz niżej): piosenka planowana bez
  dźwięków z gry i jetów (bez przycisków i delayów dla nich), log pisze, ile pominięto.
- Rozmiar okna (2026-12-19, zgłoszenie użytkownika): po ręcznej zmianie rozmiaru Tk przestaje dopasowywać okno, więc robi to
  window_follows (Advanced i przyciski przedmiotów): rośnie / maleje o tyle, ile zajmuje zmiana, i podjeżdża w górę, gdy dół
  wychodzi poza ekran. Układ głównego okna to grid: miejsce bierze i oddaje tylko log.

- Czekania w panelach narzędzi (2026-12-19, zgłoszenie użytkownika z gry: część delayów została z 1 s, czyli z wartością gry,
  gdy czas się nie wpisze albo wpadnie litera). "Wait at each time field / Unbind step" (domyślnie 600 ms) działa
  po przełączeniu narzędzia 6, przed polem czasu, po kliknięciu w pole, po Enterze oraz przed i po Unbind block; przed polem, po
  Enterze i przy Unbind dochodzi "per delay in the batch" za każdy zaznaczony delay. "Wait for a tool to open" (2000)
  także dla narzędzia 4. Wklejanie: Ctrl trzymany pełne klatki wokół V (wysłane naraz mogło wpisać samo "v"). Na
  kilka godzin domyślne były 3000 / 1000; użytkownik po teście: "wcześniejsze ustawienia tool 6 były dobre", więc wróciły.
  Pojedynczych pominiętych klików w delay czekanie nie naprawi.
- Długie delaye przy Repeats (2026-12-19): użytkownik wziął 1,93 s za błąd narzędzia 6, a to przerwa linii głównej na czas
  fragmentu z końca siatki (log Repeats teraz to mówi). Przejście zbudowanej piosenki na wersję bez Repeats: Clear Song,
  wyłączyć Repeats, Make Song, Set Delays, na końcu Fix na delayach ze STAREJ listy łączy (Make Song prostej piosenki nie rusza
  łączy delayów, a Fix przed nim zrobiłby nuty, które Make Song by rozłączył). Sprawdzone w symulacji, nie w grze.
- Test w grze 2026-12-19 wieczorem ("brzmi ok"): "The Field Of Hopes and Dreams" zbudowana Z Repeats (1068 delayów). Ostatni bieg
  w logu to Fix całej listy 7,24,48,69,357,854,1027-1068 z v9 (18:06), bez Clear Song i przebudowy. Ten sam Fix z v7 (17:38, bez
  czekania przed Unbind block) zostawił piosenkę złą; różnica to pewnie to czekanie, ale nie zmierzone. Wniosek ze słuchu, nie z
  odczytu: jeden Unbind dla wielu delayów i wiele delayów do jednego działają. Dalej NIE sprawdzone w grze: pierwszy
  krok Make Song (te same kliki co Fix), nuty co 0,01 s, przedmioty z gry, jety.
- Exe: dist/music_macro_v3.1.exe (v3.0 jest wydane na GitHubie 2026-12-12); starsze i testowe w dist/old, opis wydania dist/opis_v3.1.md.

- "Chain" i "Repeats" (2026-12-20, v3.1): DWIE niezależne opcje. Chain = co robić z nutami bliżej niż 0,05 s: Normal (domyślny;
  plan_chain(straight=True): co 0,05 s i odrabianie w następnych przerwach, bez jetów) albo 0.01 s notes (rozgałęzienia). Repeats =
  osobne pole działające z oboma (użytkownik: "repeats ma być zawsze dostępny nie jako opcja do wyboru z trzech tylko checkbox dla
  nich obu"; jeden wybór z trzech i osobne "Straight chain" odrzucone). Zapis: settings["chain"], settings["repeat"].
- Zmiana opcji na zbudowanej piosence (2026-12-20): id planu Make Song zawiera też łącza (Cell.to), gdy łańcuch nie jest prosty
  (przedtem Normal i 0.01 s miały w 24 ze 163 piosenek ten sam id, więc "done" i pominięte łączenie). saved["linked"] = delaye, którym
  makro dało inne łącza niż prosta linia; następny Make Song odpina i łączy też je, więc po Clear Song zmiana opcji nie zostawia
  starych łączy (nie trzeba Fixa ze starej listy; świat zbudowany przed tą wersją nie ma tej listy). Make Song pyta o czystą
  siatkę, gdy ostatnio budowano coś innego. saved["linked"] trzyma oba końce takiego łącza: gdy nowa piosenka jest krótsza, delay,
  który odpalało, stoi już za jej końcem. Sprawdzone testem udającym grę, nie w grze.
- Przegląd planowania 2026-12-20 (163 piosenki i 3200 losowych, oba łańcuchy z Repeats): czasy, wartości i łącza bez błędów.
  Ryzyko niezmierzone: delay powtórki bywa odpalany 0-0,04 s po chwili, gdy przestaje być zajęty (113 z 20065 ponownych
  odpaleń, 50 piosenek, ostatnie nuty fragmentu). W "The Field Of Hopes and Dreams" jeden taki z zapasem 0,01 s. Gdyby ginęła
  ostatnia nuta powtórki: w fold_repeats.usable wymagać zapasu DELAY_MIN_CS (zmieni numery delayów zbudowanych piosenek).
- Symulacja budowy 2026-12-20 (E:\WORKSPACE\musicnote_build\simsongs.py, poza repo; `py -3.13 simsongs.py 8`, kilkanaście minut):
  prawdziwe Make Song i Set Delays klikają w udawanej grze, potem to, co stoi, jest odgrywane i porównywane z plikiem piosenki, nie
  z planem makra. 157 piosenek z Music (import studia: domyślny i z wszystkimi nutami), 4 kombinacje opcji, na czystej siatce i po
  zmianie opcji: 2504 budowy, 0 błędów; celowo zepsute budowy zawsze wykryte. Ponowne odpalenia z zapasem 0-0,04 s nie giną
  też przy narzucie 3 ms na delay. Nie obejmuje: lagu, zgubionych klików, prawdziwego działania gałęzi w grze.
- Notes only jest od 2026-12-20 NA STAŁE włączone i wyszarzone (prośba użytkownika, "chwilowo": dźwięki z gry nie są jeszcze
  wspierane), niezapisywane. Kod przedmiotów i jetów zostaje, testy włączają go przez notes_only_var.set(False).

- "Move red dots with the mouse" (2026-12-15, prośba z komentarza): checkbox, nakładka przyjmuje wtedy mysz tylko na tym, co
  narysowane (puste miejsca dalej do gry); przeciągnięcie przesuwa jeden delay (dot_moves: numer -> przesunięcie od siatki,
  settings["moved_dots"]). Start biegu odznacza (inaczej kropki łapałyby kliki makra); ustawienie rogu lub zmiana
  Columns / Rows kasuje przesunięcia. NIE sprawdzone z grą pod spodem.

## Powtórzenia ("Repeats", 2026-12-09)
- Wybór użytkownika: "po przycisku", po doprecyzowaniu: AUTOMAT z łańcucha (bez ręcznego przycisku, bez pętli i licznika).
  Powtarzany fragment stoi w świecie raz (na końcu siatki, nie łączy się z niczym dalej) jako GWIAZDA (od 2026-12-11): każda
  jego nuta ma własny delay o czasie OD POCZĄTKU fragmentu (suma wartości komórek do tej nuty), a wszystkie odpala delay tuż
  przed wystąpieniem. Na linii głównej każde wystąpienie to JEDEN delay o czasie całego fragmentu. Ten delay i delay ostatniej
  nuty fragmentu mają tę samą wartość i startują razem, więc kończą się razem w KAŻDYM modelu narzutu gry (ok. 3 ms na delay),
  a każda nuta ma narzut jednego delaya: nic nie trzeba dodawać ani mierzyć. Czasy nut jak w prostym łańcuchu (cell_times,
  test_timing.FoldRepeatsTest). Opiera się na faktach: kilka wejść = LUB, delay → delay w dowolną stronę, jeden delay odpala wiele.
- Kod: timing.find_repeats (odcinki ≥ REPEAT_MIN = 10 chwil z nutami, równe odstępami i nutami, bez nakładania, longest first,
  skrót kroczący), timing.fold_repeats, Cell.to (numery odpalanych delayów; None = następny w siatce, () = nic),
  timing.chain_edges (jedyne źródło połączeń delay → delay; używa go Fix), cell_times idzie po połączeniach.
  Powtórzenie od komórki 0 nie jest składane (nic nie odpaliłoby go z łańcucha). Warunki składania: fragment trwa najwyżej
  DELAY_MAX_CS (10 s: nuty mają czas od startu w jednym delayu) i kolejne zagranie zaczyna
  się najwcześniej po 2 x czas fragmentu od poprzedniego (ZAŁOŻENIE: delay jest zajęty przez swoją wartość po odpaleniu, więc
  wcześniejsze zagranie zgubiłoby nuty; nie sprawdzone w grze). Od 2026-12-19 powtórka, która tego nie spełnia (dłuższa niż
  10 s albo pętla grana bez przerwy), składa się z krótszych fragmentów; wcześniej odpadała cała.
- GUI: pole "Repeats" w rzędzie opcji, zapisywane; zmiana planuje wczytaną piosenkę od nowa (nie w trakcie biegu).
  Po wczytaniu raport wypisuje "delay N -> a and b" dla każdej komórki, której łącza różnią się od prostej linii
  (tabela też). Użytkownik stawia łańcuch jak zawsze po kolei, a potem uruchamia Fix na wypisanych delayach (Fix łączy
  dokładnie krawędzie planu, więc usuwa też błędne łącze przez przerwę w linii) albo łączy je ręcznie.
- Wynik na piosence użytkownika (773 delaye): 3 fragmenty (19, 24 i 26 komórek, każdy 2 razy) = 710 delayów (6 pustych
  przerw), 1735 połączeń z nutami zamiast 1924; różnych wartości delayów 14 -> 43 (offsety fragmentów: więcej grup w Set Delays
  i więcej kolorów w Paint Delays). Raport: "delay 151 -> 152 and 642-660", ..., "delay 641-710 -> nothing" (fragmenty nie
  łączą się ze sobą ani z niczym dalej; Fix tylko na 6 delayach startujących). Cel użytkownika: MNIEJ delayów i dokładnie
  1:1; wersje z tyloma samymi delayami (842, commit 9059ae2) i z 3 ms (710, ec60417) odrzucone, gwiazda daje oba.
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
- Narzut gry (2026-12-09/10). Gra przedłuża każdy delay, przez który przechodzi sygnał, o ok. 3 ms (zmierzone na
  komputerze użytkownika: zrzuty ekranu w ~37 klatkach/s, początki animacji glifów 23 nut, każde zagranie dopasowane do
  planu per wysokość dźwięku, rozdzielczość ~27 ms; FPS gry 113-143; zależności od wartości delaya nie dało się rozstrzygnąć).
  Skutki: (1) po 641 delayach piosenka kończy się o ~2 s za późno (tempo ~1,8 % wolniejsze); (2) fragment z n komórek to n
  takich skoków, a jedna przerwa, która go zastępowała, tylko jeden: po każdym z 6 wystąpień linia główna ruszała o
  (n-1) x 3 ms = 0,05-0,08 s za wcześnie (użytkownik usłyszał: "idzie dalej za szybko").
  DECYZJE UŻYTKOWNIKA 2026-12-10/11: piosenki nie zmieniać ("nie dodawaj sztucznie sekund"), więc (1) zostaje (próba
  odejmowania narzutu w plan_chain, commit cd70184, wycofana; użytkownik: zwykły łańcuch "brzmi idealnie", bo to równomierne
  spowolnienie). (2) naprawione strukturą, nie stałą: patrz "Powtórzenia" (gwiazda). Poprzednie podejścia: przerwa + (n-1) x hop
  (ec60417), przerwa z tyloma delayami co fragment (9059ae2, +132 delaye).
  Kompresja wartości (jeden czas na odstęp, bez wariantów 0,10/0,11) odrzucona: wymagałaby zmiany czasów piosenki.
- Test w grze 2026-12-11 (gwiazda, 710 delayów): po naprawie dwóch delayów użytkownik przesłuchał: "wygląda na to, że działa".
  Set Delays zgubił wtedy 2 z 710 kliknięć (delaye 623 i 625 zostały z 0,11 zamiast 0,22; słychać było brak przerwy).
  Makro tego nie wykrywa; znalezione odczytem pola "Delay time" każdego delaya (tylko w moim teście).
- NIE zmierzone: czasy nut w grze w układzie gwiazdy (tylko ocena na słuch); tryb legacy delaya 1 (panel pokazuje Legacy zaznaczone na delayach 1, 2 i 152). Zmiana pola Cell zmienia id planu, więc zapisany postęp sprzed tej wersji przepada
  (numer "from delay" wpisać ręcznie).

## Studio: rozgałęzienia, przedmioty z gry, jety (2026-12-18)
- Prośba użytkownika: "chcę by to wszystko było kompatybilne z naszym musicnote na github; jeśli nasze makro tego nie wspiera,
  jak np. 0.01 sek, to trzeba go naprawić". Makro buduje dokładnie to, co planuje studio (E:\WORKSPACE\babft_note_studio,
  song.plan): sprawdzone na Megalovanii zapisanej przez studio z 60 drzwiami, 20 dźwiękami 0,01 s po nucie i 8 jetami:
  958 delayów w obu, 3615 nut w tych samych setnych, te same wartości i tryby; z Repeats 862 delaye, każde zagranie każdej
  nuty jak w planie studia (skrypt verify.py był w scratchpadzie).
- Rozgałęzienia (timing.plan_chain): każdy delay odpala ostatni delay, który kończy się co najmniej 0,05 s przed nim. Nuty
  dalej od siebie = zwykły prosty łańcuch; bliżej = kilka delayów na jednym wcześniejszym (wartości różne o 0,01 s dają
  0,01 s). Pierwsza para za blisko (albo dwa ticki w tej samej setnej) = pusty delay 0,05 s na start, piosenka zaczyna się
  o kilka setnych później po przycisku (jak studio). Głębokość (liczba delayów na drodze) rośnie z czasem, a nuty odpalone
  razem mają ją równą, więc narzut gry (ok. 3 ms na delay) nie zmienia kolejności i nie rozsuwa 0,01 s
  (test_timing.BranchTest). Gałęzie z jednego delaya zakładają, że kilka wyjść delaya działa naraz: NIE sprawdzone w grze.
- Kolejność siatki (timing._grid_order): delaye, które odpalają się po kolei, stoją razem (dziecko z mniejszym poddrzewem
  najpierw, więc siatka jest prawie w kolejności czasu). Łącze inne niż prosta linia ma tylko delay, który odpala więcej
  niż jeden albo kończy ciąg: Megalovania 4 delaye do Fix (w kolejności czasu jak w tabeli studia byłoby 28, bo rozgałęzienie
  daje dwa przeplecione ciągi). Numery delayów makra mogą się więc różnić od tabeli delayów studia.
- Łącza spoza prostej linii robi Make Song (2026-12-19, timing.odd_delays, timing.link_groups, _run_steps): PIERWSZY krok, zanim połączy nuty.
  Odpina (Unbind block) delaye, które odpala coś innego niż poprzedni w siatce, i robi każde łącze planu, które ich dotyczy;
  użytkownik układa łańcuch jak zawsze, po kolei. Powód: test w grze 2026-12-19 (1068 delayów, Repeats): użytkownik nie
  uruchomił Fixa z listy w logu, więc fragmenty nie grały, a główna linia czekała 1,45-2,29 s w ciszy ("okropne przerwy").
  Ręczny krok po budowie to zły pomysł. Od użytkownika (2026-12-19): w grze można zaznaczyć wiele delayów i odpiąć je jednym
  Unbind block oraz połączyć wiele z jednym jednym klikiem; tak robią to Make Song i Fix (ta piosenka: 27 s i 81 s). Sprawdzone testem udającym grę (test_macro.play_in_game), w grze jeszcze nie.
- (Przed 2026-12-19) raport: "The chain is not one straight line ...: after Make Song, run Fix on each" + linie "delay N -> a-b" /
  "delay N -> nothing" (jak przy Repeats, teraz zawsze, gdy jakieś Cell.to nie jest None); koniec Make Song przypomina
  "Now run Fix on delay ...". Fix PO Make Song (Fix łączy też nuty, a Make Song klikający połączoną parę ją rozłącza).
- Repeats z nutami co 0,01 s (2026-12-19, prośba użytkownika): fold_repeats szuka powtórek w kolejności czasu (nie siatki), wyjmuje
  fragmenty jako gwiazdy i resztę łączy tym samym kodem co plan_chain (timing._connect). Gdy fragment zaczyna się < 0,05 s po
  poprzedniej nucie, odpala go dodatkowy pusty delay 0,05 s przed nim. Nie składa chwil, w których startuje jet.
  Sprawdzone (tylko plan, nie w grze) na 162 piosenkach (Music/*.mid przez studio + Songs/*.nbs): każde zagranie każdej nuty w tej
  samej setnej co bez Repeats, żaden delay nie jest odpalany, gdy jest zajęty; delaye razem 139401 bez Repeats, 131532 stare
  Repeats, 121805 nowe; 82 piosenki mają mniej niż przy starych, żadna więcej. Plan piosenki zbudowanej w grze ze starymi
  Repeats może być inny (numery delayów i postęp się nie zgodzą).
- Delaye fragmentów stoją na końcu siatki i niczego nie odpalają: czy są połączone w łańcuch, czy nie, Make Song to poprawi.
- Przedmioty z gry: notes_by_tick trzyma dla nich nazwę ("door wooden F#12"), dla bloku nuty klucz (int); note_name
  przepuszcza nazwę. required_counts = 25 nut, potem przedmioty piosenki (alfabetycznie); przyciski punktów przedmiotów
  (show_item_buttons, ramka pod nutami) tworzy wczytanie piosenki; F5 łapie je po nutach; punkty zapisują się jak nuty
  (stan przyjmuje każdą nazwę). Make Song / Clear Song / Fix łączą je jak nuty. Założenie: narzędzie 4 łączy delay z
  przedmiotem tak samo jak z nutą (Ctrl + delaye, potem klik w przedmiot): NIE sprawdzone w grze.
- Jet ("random jetsound", timing.HELD): gra, dopóki jego delay jest włączony; długość w fine pitch nuty (0,05–10 s, inaczej
  1 s, jak studio). Własny delay o wartości = długość, odpalany przez delay łańcucha w chwili czas − długość (pusty, gdy
  tam nie ma nuty); w notes_by_tick pod kluczem (tick, n), timing.held_cells. Raport: "set these to the normal mode (not
  Legacy): delay ..."; tabela "(normal mode, not Legacy)". Przełączanie trybu robi użytkownik ręcznie: makro nie klika pola
  Legacy, dopóki nie zmierzymy, gdzie jest (zapytać użytkownika). NIE sprawdzone w grze: jet w trybie normalnym.
- Ryzyko: plik NBS z innym własnym instrumentem (nie z gry) też da przedmiot z punktem do złapania.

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
