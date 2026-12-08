# musicnote — makro NBS do Build A Boat For Treasure (Roblox)

Python + tkinter (Windows). Czyta .nbs, w grze łączy nuty z delayami (narzędzie 4)
i ustawia czasy delayów (narzędzie 6). Cel: jak najszybciej, ale bez błędów.
Odpowiadaj po polsku. Czasy w sekundach ("85 s"). Tryb: najmniejsza pełna zmiana.

## Pliki i narzędzia
- Kod: musicnote.py. Punkt wyjścia: stuff/music+++/music+++/music___.py (27.08.2026, budowa z Ctrl).
  Duża przebudowa na wzór malarza; zbędne funkcje (skew, Down/Up) wypadają.
- Malarz (wzór mechaniki): E:\WORKSPACE\babft_image_painter — painting.py, checkpoint.py,
  logging_config.py, windows.py, corners.py (4 rogi, refine_corners), README.md, TESTING.md.
- Piosenki: D:\PROGRAMY\Minecraft Note Block Studio\Songs (plik ".nbs" bez nazwy: glob go nie widzi).
- git nie jest w PATH: C:\Users\Mati\AppData\Local\GitHubDesktop\app-3.6.10\resources\app\git\cmd\git.exe
- Python: pynbs jest w 3.13 (py -3.13); w 3.14 po `py -3.14 -m pip install pynbs keyboard`.
  Testy: `py -3.13 -m unittest discover` (test_macro podstawia mysz i klawiaturę).

## Fakty o grze
- Kamera płasko nad siatką delayów; cała siatka i nuty widoczne bez ruszania kamery.
  Overlay: 4 rogi, homografia daje kropkę w każdej komórce. Punkty łapane F5.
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
- Unbind w GUI narzędzia 4: nie używać bez potwierdzenia użytkownika.
- Narzędzie 6: wartości 0,05–10 s, krok 0,01; poza zakresem gra zaokrągla (niekorzystnie).
  Wiele bloków z przytrzymanym Shiftem; Shift Lock musi być wyłączony
  (Roblox Settings → Shift Lock Switch: Off).
- Delay: po odpaleniu włącza się po swojej wartości i jest włączony przez czas równy wartości
  (dłużej, jeśli wejście jest przytrzymane). Sygnał w trakcie działania jest ignorowany.
  Kilka wejść działa jak LUB. Połączenia delay→delay można robić w dowolną stronę, pętle działają.
- Bramki logiczne są szybsze od delayów (bez minimum 0,05 s); używamy ich tylko do generatora impulsu.
- Roblox wyrzuca po 20 min bez wejścia.

## Ustalenia
- Budowa nuta po nucie: dla każdej (nuta, pozycja) Ctrl+klik we wszystkie jej delaye, puść Ctrl,
  klik w nutę, czekanie. Jednostka postępu i logu = partia (nuta, pozycja).
- Czekanie po kliku w nutę = baza + a × delaye_w_partii + b × połączenia_w_budowie.
- Czasy delayów: zaokrąglać czas od początku piosenki (delay_i = zaokr(T_i) − zaokr(T_i−1)),
  przerwy > 10 s dzielić na dodatkowy delay, ticki < 0,05 s: 0,05 i odjąć od następnych.
- Powtórzenia (ostatni etap, po testach w grze): fragment budowany raz, odpalany z łańcucha-licznika;
  delay licznika podłączony do fragmentu ma 0,05 s; start przez generator krótkiego impulsu z bramek
  (przytrzymany przycisk daje stały sygnał). Powtarzany fragment dłuższy niż impuls z zapasem.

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
  atomowy zapis (checkpoint.save_state), opcjonalny log (RotatingFileHandler), 4 rogi.
  NIE przenosimy: Knob/PaintPace, sprawdzania pikseli, rund napraw.
- Commit i push tylko na gałęzi nie-main (np. claude/affectionate-rubin-rnrdsz). Merge i przebudowa exe
  dopiero po testach użytkownika w grze i na jego prośbę.
- Przy długich testach w grze klikaj co najwyżej co 15 min.

## Stan (2026-12-08)
Kroki 0-6 zrobione na gałęzi, NIE testowane w grze. Pliki: musicnote.py (GUI i wejście), timing.py,
guards.py, checkpoint.py + test_*.py.
Klawisze jak w malarzu: F5 łapie punkt (rogi, nuty, Delay Timer UI; przycisk wybiera, który),
F6 start (tylko gdy Roblox z przodu) / pauza po partii, F7 stop od razu, F8 siatka.
Stan (punkty, siatka, piosenka, ustawienia, postęp, rozmiar okna) i log: %APPDATA%\BABFT Music Macro
(zmienna MUSICNOTE_DATA zmienia folder; testy zawsze ustawiają tymczasowy).
Przesunięte okno Roblox przesuwa punkty, zmieniony rozmiar blokuje start.
Narzędzie w grze ma nie być w ręce przy F6; po pauzie i końcu makro samo je chowa.
Zostały: 7 (powtórzenia, po testach w grze) i 8 (opcje).
## Plan (każdy krok: test → poprawka)
0. Klon mabe6/musicnote do E:\WORKSPACE\musicnote, music___.py → musicnote.py na gałęzi, commit bez zmian.
1. timing.py (bez windll/keyboard): plan partii z NBS, czasy delayów (zaokrąglanie od początku, limity),
   grupy narzędzia 6, czas czekania, tick ↔ czas w piosence.
2. GUI: FPS i współczynniki zamiast stałych; 4 rogi z malarza; usunąć skew i Down/Up.
3. _wait ze strażnikami; usunąć klik w delay 0 przy odliczaniu; przytrzymanie kliku ≥ 1 klatka; F7 od razu.
4. Log partii (nuta, pozycja, delaye, połączenia w budowie, użyte i faktyczne czasy) i grup narzędzia 6;
   wyszukanie po czasie w piosence (np. 85 s), w których partiach są nuty tego ticka.
5. Zapis postępu po kliku w nutę; wznawianie od partii. Pauza w trakcie zaznaczania: wyczyścić
   zaznaczenie i powtórzyć partię. OTWARTE: jak czyścić zaznaczenie ("4" dwa razy?), sprawdza użytkownik.
6. Narzędzie 6: postęp per grupa, kontrola Shift Lock.
7. Powtórzenia (po testach: impuls przez łańcuch delayów, nuta na krótki impuls).
8. Opcjonalnie: Unbind po teście, przewidywany czas do końca, ostrzeżenie AFK w pauzie.
