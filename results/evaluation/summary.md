# Ergebnisse der zwei Transferexperimente

Der Baum verwendet in allen drei Blättern gewichtetes Jacobi. Er hat nur auf das Verhältnis der mittleren x- und y-Kopplung aufgeteilt. Bei einem Verhältnis von ungefähr vier zu eins oder stärker vergröbert er in der stärker gekoppelten Richtung. Dazwischen vergröbert er in beiden Richtungen. Die feste Wahl aus den Trainingsläufen ist Gauß–Seidel mit Vergröberung in beiden Richtungen. Die Richtungs-Faustregel verwendet gewichtetes Jacobi und wählt bei ungleichen Mittelwerten die stärker gekoppelte Achse.

| Test | Baum erfolgreich | Feste Wahl erfolgreich | Faustregel erfolgreich | Feste Zeit / Baumzeit | Regelzeit / Baumzeit |
|---|---:|---:|---:|---:|---:|
| $127\times127$, bekannte Materialfamilien | 7/7 | 7/7 | 5/7 | 2,90 | 0,99 |
| Quadratische Einschlüsse, bekannte Gittergrößen | 12/12 | 12/12 | 12/12 | 5,29 | 1,06 |

Die Zeiten umfassen Auswahl, Hierarchieaufbau und Lösung. Die letzten zwei Spalten zeigen die Mediane der fallweise gepaarten Zeitverhältnisse bei Erfolg beider Verfahren. Ein Wert über eins bedeutet, dass der Baum im Median weniger Zeit gebraucht hat. Ein Fall gilt als erfolgreich, wenn alle drei Wiederholungen innerhalb von 500 Zyklen ein relatives Residuum von höchstens $10^{-8}$ erreichen.

Auf dem großen Gitter wählten Baum und Faustregel für alle fünf gemeinsam erfolgreichen Fälle dieselbe Variante. Bei den Schichten und bei den Zonen mit wechselnder Leitungsrichtung vergröberte der Baum in beiden Richtungen und erreichte die Toleranz. Die Faustregel vergröberte nur in y und erreichte dort jeweils das Zykluslimit. Beim Materialtransfer wählten sie in acht von zwölf Fällen dieselbe Variante. Für die vier Einschlüsse mit Richtungskontrast vier wählte der Baum die beidseitige Vergröberung und erreichte die Toleranz in diesen Messungen schneller.

## Fälle mit einer schnelleren Konfiguration

Nach dem Vergleich wurden in zwei ausgewählten Fällen alle sechs Konfigurationen separat nachgemessen. Die folgende Tabelle enthält Medianzeiten für Aufbau und Lösung. Die gelernten Regeln und die beiden Baselines waren zu diesem Zeitpunkt festgelegt.

| Fall | Vom Baum gewähltes Jacobi nur in x | Schnellstes gemessenes Jacobi in x und y |
|---|---:|---:|
| $127\times127$, konstant $k_x:k_y=8:1$ | 272,67 ms, 163 Zyklen | 119,71 ms, 102 Zyklen |
| $63\times63$, Einschluss mit x-Kontrast 25 | 112,34 ms, 213 Zyklen | 100,97 ms, 254 Zyklen |

Im ersten Fall kostete die Baumwahl etwa das 2,28-Fache der besten nachgemessenen Zeit. Im zweiten Fall benötigte die schnellere Konfiguration mehr Zyklen. Die Ergebnisse zeigen, warum die Zeit bis zur Toleranz für die Auswahl entscheidend ist und wie sich eine feste Schwelle bei einer neuen Gittergröße oder einem lokalen Einschluss auswirken kann.

Die Residualgrafik zeigt links den Fall mit konstantem Verhältnis $100:1$ auf dem großen Gitter und rechts den Einschluss mit x-Kontrast 25. [Residualverläufe](residuals.png)
