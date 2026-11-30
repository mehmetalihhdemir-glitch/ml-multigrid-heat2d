# ML-Mehrgitterlöser für stationäre 2D-Wärmeleitung

Ich möchte herausfinden, ob ein einfaches ML-Modell anhand der Systemmatrix einen passenden Glätter und Gittertransfer wählen kann. Entscheidend ist für mich, wie schnell die jeweilige Kombination eine vorgegebene Residualtoleranz erreicht.

Angefangen habe ich mit der Poisson-Gleichung. Damit habe ich einen Referenzfall, an dem ich den Mehrgitterlöser später prüfen kann.

## Ausführen

Getestet mit Python 3.12. Die Befehle im Projektordner ausführen.

```sh
python -m pip install -r requirements.txt
python verify_poisson.py
```

## Diskretisierung

`poisson.py` diskretisiert $-\Delta u=f$ auf dem Einheitsquadrat mit $u=0$ am Rand. Bei $n_x$ und $n_y$ inneren Punkten pro Richtung sind die Gitterabstände $h_x=1/(n_x+1)$ und $h_y=1/(n_y+1)$. Für die negative zweite Ableitung in jeder Richtung verwende ich den Stencil $(-1,2,-1)$ mit dem jeweiligen Faktor $1/h_x^2$ oder $1/h_y^2$. Die beiden Richtungsanteile setze ich mit Kronecker-Produkten zusammen. Neben dem Rand bleibt der Diagonaleintrag erhalten. Der Term des Randnachbarn fällt weg, weil dort $u=0$ gilt.

Die Werte liegen in einem Array der Form `(ny, nx)`. Beim Abflachen läuft `ix` zuerst. Die Nummerierung beginnt bei null, also `k = iy * nx + ix`.

## Was ich geprüft habe

- **Kleine Gitter.** Für $3\times3$ und $2\times3$ innere Punkte prüft das Skript sämtliche Matrixeinträge gegen die erwarteten Werte. Dazu kommt der Sonderfall mit einem einzigen inneren Punkt.
- **Vergleich mit der Handrechnung.** Auf dem $3\times3$-Gitter vergleiche ich `spsolve` mit der von Hand berechneten Lösung für die konstante Wärmequelle $f=16$. Der Faktor $1/h^2=16$ steckt bereits in `poisson_matrix(3, 3)`. Multipliziere ich das System für die Handrechnung mit $h^2$, steht rechts entsprechend $h^2f=1$.
- **Fehler bei Gitterverfeinerung.** Für $u_\star=\sin(\pi x)\sin(\pi y)$ und $f=2\pi^2u_\star$ löst das Skript das System auf vier Gittern. Am relativen Residuum sehe ich, wie genau das diskrete System gelöst wurde. Der maximale Knotenfehler misst die Abweichung von der exakten Lösung an den Gitterpunkten. Aus dem Verhältnis der Fehler bei halbiertem Gitterabstand bestimme ich die beobachtete Konvergenzordnung.
