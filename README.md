# ML-Mehrgitterlöser für stationäre 2D-Wärmeleitung

Kann ein flacher Entscheidungsbaum aus der Systemmatrix eine Mehrgitterkonfiguration auswählen, die schneller dieselbe Residualtoleranz erreicht als eine feste Wahl oder eine Richtungs-Faustregel?

## Numerisches Modell

Das Modell ist $-\nabla\cdot(K\nabla u)=f$ auf dem Einheitsquadrat mit $u=0$ am Rand. $K$ ist diagonal mit den Komponenten $k_x$ und $k_y$. Für konstante Koeffizienten setzt `poisson.py` den Fünfpunkt-Stencil aus seinen x- und y-Anteilen zusammen. `variable_conductivity.py` bildet an jeder Gitterkante einen gemeinsamen Fluss mit harmonisch gemittelter Leitfähigkeit ab.

`multigrid.py` implementiert den geometrischen V-Zyklus mit linearer Interpolation pro vergröberter Achse, $R=P^\top$ und $A_c=RAP$. Jede Ebene verwendet vor und nach der Korrektur einen Glättungsschritt. Zur Auswahl stehen gewichtetes Jacobi mit $\omega=2/3$ und vorwärts laufendes Gauß–Seidel sowie Vergröberung in beiden Achsen, nur in x oder nur in y.

## Ausführen

Die Messungen wurden mit Python 3.12 und den Versionen in `requirements.txt` ausgeführt. Im Projektordner mit der gewünschten Python-Umgebung ausführen:

```sh
python -m pip install -r requirements.txt
python verify_poisson.py
python evaluate.py --output results/evaluation-local
```

`evaluate.py` trainiert mit den mitgelieferten Labels in `results/train`. Für eine vollständig neue Messung zuerst die Trainingsläufe wiederholen, dann die Auswahl mit diesen Labels prüfen:

```sh
python benchmark.py --output results/train-local
python evaluate.py --training results/train-local --output results/evaluation-local
```

Für die mitgelieferten Messungen waren `OPENBLAS_NUM_THREADS` und `OMP_NUM_THREADS` jeweils auf `1` gesetzt. Die Programmausgaben und CSV-Dateien verwenden einen Dezimalpunkt.

Die Prüfskripte zeigen den Aufbau Schritt für Schritt. `verify_poisson.py` prüft den Stencil, die Handrechnung auf dem $3\times3$-Gitter und die zweite Ordnung für eine glatte Sinuslösung. `jacobi.py`, `jacobi_smoothing.py`, `coarse_grid.py` und `two_grid.py` zeigen Glättung und Korrektur an kleinen Beispielen. `anisotropy.py` und `variable_conductivity.py` vergleichen Materialfälle mit den sechs Konfigurationen.

## Auswahl und Testprotokoll

Das Training umfasst 34 Systeme auf $31\times31$ und $63\times63$ inneren Punkten. Das Label eines Systems ist die Variante mit der kleinsten medianen Zeit aus Hierarchieaufbau und Lösung unter den in allen Wiederholungen erfolgreichen Varianten. Der Baum hat Tiefe höchstens zwei und erhält die Gittergröße, den Logarithmus des Verhältnisses der mittleren x- und y-Kopplung und deren Variationskoeffizienten pro Richtung.

Die feste Wahl wird anhand der Trainingsmessungen nach Erfolgszahl und anschließend nach Medianzeit ausgewählt. Die Faustregel nimmt den häufigsten Sieger-Glätter aus den Trainingslabels und vergröbert in der Richtung mit der größeren mittleren Kopplung. Bei Gleichstand vergröbert sie in beiden Richtungen.

- **Gittertransfer.** Sieben Fälle aus den bekannten Materialfamilien auf $127\times127$ inneren Punkten.
- **Materialtransfer.** Zwölf Fälle mit einem zentralen quadratischen Einschluss auf den beiden bekannten Gittergrößen. Der Einschluss leitet isotrop oder in einer Richtung stärker als der Hintergrund. Verwendet werden die Kontraste vier und 25.

Alle Varianten lösen je Fall dieselbe Gleichung mit $b_i=1$, einer Nullschätzung, einem Limit von 500 Zyklen und einem relativen Residuum von höchstens $10^{-8}$. Drei Wiederholungen pro Verfahren und Fall laufen in reproduzierbar gemischter Reihenfolge. Die Testzeit umfasst Auswahl einschließlich Merkmalsextraktion, Hierarchieaufbau und Lösung. Der Median der Quotienten aus Baseline- und Baumzeit wird auf Fällen berechnet, die beide Verfahren erfolgreich lösen.

## Ergebnisse

- [Kompakte Ergebnistabelle und Einordnung](results/evaluation/summary.md)
- [Residualverläufe](results/evaluation/residuals.png)
- [Gelernte Regeln](results/evaluation/tree.txt)
- [Testfälle und gewählte Varianten](results/evaluation/test_cases.csv)
- [Nachmessung aller sechs Konfigurationen in zwei ausgewählten Fällen](results/evaluation/configuration_audit.csv)
- [Rohmessungen und Einstellungen](results/evaluation/)

Die Nachmessung lässt sich mit `python evaluate.py --audit-only --output results/evaluation-local` wiederholen.

Die gemessenen Zeiten und daraus erzeugten Trainingslabels hängen von der Ausführungsumgebung und der Implementierung der Glätter ab. Die 34 Trainingsfälle bilden eine kleine, bewusst strukturierte Auswahl. Die Ergebnisse beziehen sich auf die aufgeführten Transferfälle.
