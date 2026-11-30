# ML-Mehrgitterlöser für stationäre 2D-Wärmeleitung

Ich möchte herausfinden, ob ein einfaches ML-Modell anhand der Systemmatrix einen passenden Glätter und Gittertransfer wählen kann. Entscheidend ist für mich, wie schnell die jeweilige Kombination eine vorgegebene Residualtoleranz erreicht.

Angefangen habe ich mit der Poisson-Gleichung als Referenzfall. Darauf aufbauend habe ich einen geometrischen Mehrgitterlöser in Python implementiert. Im Benchmark vergleiche ich gewichtetes Jacobi und Gauß–Seidel mit Gittervergröberung in x, in y oder in beiden Richtungen. Ein Entscheidungsbaum wählt daraus eine der sechs Konfigurationen. Zum Vergleich verwende ich eine feste Konfiguration aus den Trainingsmessungen und eine Faustregel, die sich an der stärkeren Richtungskopplung orientiert.

## Ergebnisse

| Test | Entscheidungsbaum | Feste Konfiguration | Richtungs-Faustregel |
| --- | ---: | ---: | ---: |
| Größeres Gitter (127 × 127) mit bekannten Materialfamilien | 7/7 | 7/7 | 5/7 |
| Quadratische Einschlüsse auf bekannten Gittergrößen | 12/12 | 12/12 | 12/12 |

Ein Fall zählt als erfolgreich, wenn alle drei Wiederholungen innerhalb von 500 V-Zyklen ein relatives Residuum von höchstens $10^{-8}$ erreichen. Zur Laufzeit zählen die Auswahl der Konfiguration, der Aufbau der Gitterhierarchie und das Lösen des Gleichungssystems.

Auf dem größeren Gitter erreichte der Baum die Toleranz in zwei Fällen, in denen die Faustregel am Zykluslimit stoppte. In den fünf Fällen, die beide Verfahren lösten, lagen ihre Laufzeiten im Median praktisch gleichauf.

Der Baum nutzte nur das Verhältnis der mittleren Kopplungen in x und y und wählte durchgehend gewichtetes Jacobi. Bei einem Fall mit konstantem Leitfähigkeitsverhältnis von 8:1 brauchte die gewählte Konfiguration etwa 2,28-mal so lange wie die schnellste nachgemessene Konfiguration. Für diesen Fall hätte sich eine Vergröberung in beiden Richtungen gelohnt.

![Verlauf des relativen Residuums über die V-Zyklen für zwei Testfälle](results/evaluation/residuals.png)

Links ist ein Fall mit einem konstanten Leitfähigkeitsverhältnis von 100:1 auf dem größeren Gitter zu sehen. Rechts ist ein Fall mit einem lokalen Einschluss und einem Kontrast von 25 in x-Richtung dargestellt.

[Vollständige Auswertung](results/evaluation/summary.md) · [Gelernte Entscheidungsregeln](results/evaluation/tree.txt)

## Ausführen

Die Befehle im Projektordner ausführen. Der Poisson-Prüflauf wurde mit Python 3.12 getestet.

```sh
python -m pip install -r requirements.txt
python verify_poisson.py
python benchmark.py --output results/reproduced/train
python evaluate.py --training results/reproduced/train --output results/reproduced/evaluation
```

`benchmark.py` misst die sechs Konfigurationen auf den Trainingsfällen. `evaluate.py` trainiert den Entscheidungsbaum und wertet beide Transferexperimente aus. Die Befehle legen einen neuen Lauf unter `results/reproduced/` ab.

Die Nachmessung aller sechs Konfigurationen in den zwei ausgewählten Testfällen lässt sich separat ausführen.

```sh
python evaluate.py --training results/reproduced/train --output results/reproduced/audit --audit-only
```

## Code und Messdaten

- [`poisson.py`](poisson.py) und [`variable_conductivity.py`](variable_conductivity.py) bauen die Systemmatrizen für den Poisson-Referenzfall und für Wärmeleitung mit variablen Koeffizienten auf.
- [`multigrid.py`](multigrid.py) enthält die Gitterhierarchie, die beiden Glätter und den V-Zyklus.
- [`verify_poisson.py`](verify_poisson.py) prüft die Diskretisierung anhand kleiner Gitter und einer bekannten Lösung.
- [`benchmark.py`](benchmark.py) und [`evaluate.py`](evaluate.py) führen die Trainingsmessungen und die Auswertung durch. Die veröffentlichten Messdaten liegen unter [`results/train/`](results/train/) und [`results/evaluation/`](results/evaluation/).

## Poisson-Referenzfall

`poisson.py` diskretisiert $-\Delta u=f$ auf dem Einheitsquadrat mit $u=0$ am Rand. Bei $n_x$ und $n_y$ inneren Punkten pro Richtung sind die Gitterabstände $h_x=1/(n_x+1)$ und $h_y=1/(n_y+1)$. Für die negative zweite Ableitung in jeder Richtung verwende ich den Stencil $(-1,2,-1)$ mit dem jeweiligen Faktor $1/h_x^2$ oder $1/h_y^2$. Die beiden Richtungsanteile setze ich mit Kronecker-Produkten zusammen. Neben dem Rand bleibt der Diagonaleintrag erhalten. Der Term des Randnachbarn fällt weg, weil dort $u=0$ gilt.

Die Werte liegen in einem Array der Form `(ny, nx)`. Beim Abflachen läuft `ix` zuerst. Die Nummerierung beginnt bei null, also `k = iy * nx + ix`.

### Was ich geprüft habe

- **Kleine Gitter.** Für $3\times3$ und $2\times3$ innere Punkte prüft das Skript sämtliche Matrixeinträge gegen die erwarteten Werte. Dazu kommt der Sonderfall mit einem einzigen inneren Punkt.
- **Vergleich mit der Handrechnung.** Auf dem $3\times3$-Gitter vergleiche ich `spsolve` mit der von Hand berechneten Lösung für die konstante Wärmequelle $f=16$. Der Faktor $1/h^2=16$ steckt bereits in `poisson_matrix(3, 3)`. Multipliziere ich das System für die Handrechnung mit $h^2$, steht rechts entsprechend $h^2f=1$.
- **Fehler bei Gitterverfeinerung.** Für $u_\star=\sin(\pi x)\sin(\pi y)$ und $f=2\pi^2u_\star$ löst das Skript das System auf vier Gittern. Am relativen Residuum sehe ich, wie genau das diskrete System gelöst wurde. Der maximale Knotenfehler misst die Abweichung von der exakten Lösung an den Gitterpunkten. Aus dem Verhältnis der Fehler bei halbiertem Gitterabstand bestimme ich die beobachtete Konvergenzordnung.
