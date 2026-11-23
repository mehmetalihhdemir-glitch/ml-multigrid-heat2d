# ML-Mehrgitterlöser für stationäre 2D-Wärmeleitung

## Meilenstein 1 · Poisson-Diskretisierung

`poisson.py` diskretisiert $-\Delta u=f$ auf dem Einheitsquadrat mit homogenen Dirichlet-Randbedingungen. Für `nx` und `ny` innere Punkte gelten $h_x=1/(n_x+1)$ und $h_y=1/(n_y+1)$. Die nullbasierte Nummerierung lautet `k = iy * nx + ix`. Zweidimensionale Werte liegen als Array der Form `(ny, nx)` vor und werden zeilenweise abgeflacht.

Die drei Diagonalen `(-1, 2, -1)` repräsentieren die negative zweite Ableitung in einer Richtung. Die Kroneckerprodukte setzen daraus die beiden Richtungsanteile zusammen. Der Beitrag zum Diagonaleintrag bleibt auch neben dem Dirichlet-Rand erhalten. Bei Randwert null verschwindet der entsprechende Nachbarterm.

## Ausführen

Getestet mit Python 3.12. Im entpackten Ordner ausführen:

```sh
python -m pip install -r requirements.txt
python verify_poisson.py
```

Der Prüflauf vergleicht die vollständigen Matrizen für $3\times3$ und $2\times3$ innere Punkte und prüft den Spezialfall mit einem einzigen inneren Punkt. Für $3\times3$ innere Punkte und die konstante Wärmequelle $f=16$ vergleicht er außerdem die Lösung von `spsolve` mit der Handrechnung. Die Matrix `poisson_matrix(3, 3)` enthält den Faktor $1/h^2=16$. Daher steht im Code $f=16$ auf der rechten Seite. In der mit $h^2$ multiplizierten Handrechnung ist die rechte Seite $h^2f=1$.

Für $u_\star=\sin(\pi x)\sin(\pi y)$ und $f=2\pi^2u_\star$ löst `spsolve` das System auf vier Gittern. Das relative Residuum $\|b-Au_h\|_2/\|b\|_2$ misst, wie gut die Lösung das diskrete System erfüllt. Der maximale Knotenfehler $\|u_h-u_\star|_h\|_\infty$ misst die Abweichung von der exakten Lösung an den Gitterpunkten. Bei halbiertem Gitterabstand ergibt sich aus dem Fehlerverhältnis die beobachtete Konvergenzordnung.
