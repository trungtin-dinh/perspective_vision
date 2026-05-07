## Table des matières

- Géométrie projective et coordonnées homogènes
- Détection de contours — L'algorithme de Canny
- Détection de droites — La transformée de Hough
- Détection apprise — Filtres conv1 de ResNet18
- Classification des droites par orientation
- Estimation des points de fuite — RANSAC dans ℙ²
- Ligne d'horizon à partir des points de fuite
- Classification de la perspective et lecture géométrique

---

## Géométrie projective et coordonnées homogènes

### Pourquoi la géométrie projective ?

Des lignes parallèles qui s'éloignent semblent se rejoindre en un seul point — le **point de fuite**.  Ce phénomène ne peut être décrit dans le plan euclidien ordinaire $\mathbb{R}^2$, où des droites parallèles ne se croisent jamais.  Le **plan projectif** $\mathbb{P}^2$ ajoute une *droite à l'infini* $\ell_\infty$ à $\mathbb{R}^2$, de sorte que toute famille de droites parallèles se croise en un point unique sur $\ell_\infty$.

### Coordonnées homogènes

Un point $(x, y) \in \mathbb{R}^2$ est représenté dans $\mathbb{P}^2$ par la classe d'équivalence

$$\mathbf{p} = (X : Y : W) \sim (\lambda X : \lambda Y : \lambda W), \quad \lambda \neq 0.$$

Le plongement canonique est $(x, y) \mapsto (x, y, 1)$.  À l'inverse, un point fini $(X, Y, W)$ avec $W \neq 0$ correspond au point euclidien $(X/W,\; Y/W)$.  Un point avec $W = 0$ — p. ex. $(\cos\theta, \sin\theta, 0)$ — représente un **point à l'infini** dans la direction $\theta$ ; c'est le point de fuite de toutes les droites d'orientation $\theta$.

### Droites dans ℙ²

Une droite est également un triplet $\boldsymbol{\ell} = (a, b, c)^\top$, et un point $\mathbf{p} = (X, Y, W)^\top$ est sur $\boldsymbol{\ell}$ si et seulement si

$$\boldsymbol{\ell}^\top \mathbf{p} = aX + bY + cW = 0.$$

### Intersection et jointure par produit vectoriel

Par la **dualité** de $\mathbb{P}^2$ :

- **Intersection** des droites $\boldsymbol{\ell}_1$ et $\boldsymbol{\ell}_2$ : $\;\;\mathbf{p} = \boldsymbol{\ell}_1 \times \boldsymbol{\ell}_2$
- **Droite passant** par $\mathbf{p}_1$ et $\mathbf{p}_2$ : $\;\;\boldsymbol{\ell} = \mathbf{p}_1 \times \mathbf{p}_2$

Le produit vectoriel est le produit vectoriel standard de $\mathbb{R}^3$ appliqué aux triplets homogènes.  Cette opération algébrique unique calcule à la fois les intersections et les jointures, et gère élégamment les points à l'infini.

### Conséquence pratique

Étant donné deux segments d'image $s_1$ et $s_2$ appartenant à la même famille de droites 3D parallèles, leurs représentations de droites homogènes $\boldsymbol{\ell}_1, \boldsymbol{\ell}_2$ se croisent au point de fuite

$$\mathbf{v} = \boldsymbol{\ell}_1 \times \boldsymbol{\ell}_2 \in \mathbb{P}^2.$$

Si $\mathbf{v}$ a $W \approx 0$, les droites sont réellement parallèles dans l'image.

---

## Détection de contours — L'algorithme de Canny

Le détecteur de Canny (John Canny, 1986) trouve des contours fins, bien localisés et avec un rapport signal/bruit optimal.  Les quatre étapes sont :

### 1. Flou gaussien

$$G_\sigma(x,y) = \frac{1}{2\pi\sigma^2} \exp\!\left(-\frac{x^2+y^2}{2\sigma^2}\right)$$

Convoluer l'image $I$ avec $G_\sigma$ supprime le bruit avant le calcul du gradient.  La taille du noyau est dérivée de $\sigma$ comme $k = 2\lceil 2\sigma \rceil + 1$ (impair).

### 2. Module et direction du gradient

Les opérateurs de Sobel approximent les dérivées partielles :

$$G_x = \begin{pmatrix}-1&0&1\\-2&0&2\\-1&0&1\end{pmatrix} * I, \qquad G_y = \begin{pmatrix}-1&-2&-1\\0&0&0\\1&2&1\end{pmatrix} * I$$

$$|G| = \sqrt{G_x^2 + G_y^2}, \qquad \theta = \operatorname{atan2}(G_y, G_x).$$

### 3. Suppression des non-maxima

Chaque pixel n'est conservé que si son module de gradient est localement maximal dans la direction $\theta$.  Cela amincit les contours à une largeur d'un seul pixel.

### 4. Seuillage par hystérésis

Deux seuils $T_\mathrm{bas} < T_\mathrm{haut}$ :

- Pixels avec $|G| > T_\mathrm{haut}$ : **contours forts** (toujours conservés).
- Pixels avec $T_\mathrm{bas} \le |G| \le T_\mathrm{haut}$ : **contours faibles** (conservés uniquement s'ils sont connectés à un contour fort).
- Pixels avec $|G| < T_\mathrm{bas}$ : supprimés.

---

## Détection de droites — La transformée de Hough

### Paramétrage standard

Une droite dans le plan image est paramétrisée par sa distance normale $\rho$ à l'origine et son angle $\theta$ :

$$\rho = x\cos\theta + y\sin\theta, \qquad \rho \in \mathbb{R},\; \theta \in [0°,180°).$$

Pour chaque pixel de contour $(x_i, y_i)$ et chaque $\theta_k$ discret, la valeur $\rho_k = x_i\cos\theta_k + y_i\sin\theta_k$ est calculée, et la cellule accumulatrice $A[\rho_k, \theta_k]$ est incrémentée.  Les maxima locaux dans $A$ correspondent à des droites soutenues par de nombreux pixels colinéaires.

### Transformée de Hough probabiliste (PHT)

OpenCV implémente la PHT (Matas et al., 2000), qui traite un *sous-ensemble aléatoire* de pixels de contour et produit des **segments** de droite explicites.  Paramètres clés :

| Paramètre | Rôle |
|-----------|------|
| Seuil accumulateur | Votes minimum $A[\rho,\theta]$ pour accepter un segment |
| Longueur min. du segment | Rejeter les très courts segments |
| Écart max. dans la ligne | Combler les petites discontinuités entre points colinéaires |
| Résolution ρ | Quantification spatiale de l'accumulateur |
| Résolution θ | Quantification angulaire de l'accumulateur |

---

## Détection apprise — Filtres conv1 de ResNet18

### Motivation

Les détecteurs de contours classiques comme Canny reposent sur des opérateurs gaussiens/Sobel fabriqués à la main à forme mathématique fixe.  Une approche *apprise* utilise à la place des filtres dont les coefficients sont optimisés de bout en bout sur de grands ensembles de données d'images, capturant potentiellement des motifs locaux plus riches.

### La couche conv1 de ResNet18

La première couche convolutionnelle de ResNet18 (He et al., 2016) consiste en **64 filtres de taille 7 × 7** entraînés par rétropropagation sur ImageNet (1,28 M d'images, 1 000 classes).  Chaque filtre $\mathbf{f}_k \in \mathbb{R}^{3 \times 7 \times 7}$ traite un patch RGB de 7×7.

### Notre approche

1. **Extraction des poids** : charger ResNet18 pré-entraîné (torchvision), extraire `conv1.weight` de forme $(64, 3, 7, 7)$, moyenner sur les 3 canaux RGB → forme $(64, 7, 7)$.  Sauvegarder en cache `.npy` de 25 Ko.

2. **Corrélation croisée** : appliquer chacun des 64 filtres $\mathbf{f}_k \in \mathbb{R}^{7 \times 7}$ à l'image en niveaux de gris $I$ avec rembourrage identique (BORDER\_REFLECT) :

$$F_k(x,y) = \sum_{u=-3}^{3}\sum_{v=-3}^{3} \mathbf{f}_k[u{+}3, v{+}3]\cdot I(x{+}u,\, y{+}v).$$

Cela correspond à la convention de `F.conv2d` de PyTorch (corrélation croisée, non convolution).

3. **Agrégation RMS** :

$$E(x,y) = \sqrt{\frac{1}{64}\sum_{k=1}^{64} F_k(x,y)^2}$$

4. **Normalisation et seuillage** : $\hat{E} = (E - \min E)/(\max E - \min E)$ ; carte binaire $B = \mathbb{1}[\hat{E} > \tau]$.

### Interprétation

Les visualisations des filtres conv1 de ResNet18 (Zeiler & Fergus, 2014) montrent des détecteurs de contours orientés de type Gabor, des détecteurs de blobs et des filtres d'opposition de couleur — une base plus riche que les noyaux Sobel fixes utilisés par Canny.  Après entraînement sur ImageNet, de nombreux filtres répondent sélectivement à des orientations et fréquences statistiquement les plus informatives pour reconnaître des objets du monde réel.

### Considérations de ressources

Le téléchargement du modèle de 44 Mo se produit une seule fois par instance Streamlit ; les exécutions suivantes chargent le fichier `.npy` de 25 Ko en cache.  À l'inférence, les 64 appels `cv2.filter2D` ne nécessitent que NumPy et OpenCV — aucune dépendance torch après mise en cache.

---

## Classification des droites par orientation

### Objectif

Les droites appartenant à la même famille 3D de droites parallèles partagent approximativement le même angle d'orientation dans l'image.  Le clustering regroupe les segments détectés par orientation avant l'estimation des points de fuite.

### Algorithme

1. **Histogramme d'angles** : calculer l'orientation $\theta_i = \operatorname{atan2}(y_2 - y_1,\, x_2 - x_1) \bmod 180°$ pour chaque segment ; binnariser en $N = 180$ cases couvrant $[0°, 180°)$.

2. **Lissage circulaire** avec une fenêtre uniforme de largeur 7 cases (avec bouclage à $180° \equiv 0°$).

3. **Extraction greedy des pics** avec suppression des non-maxima : sélectionner répétitivement le maximum de l'histogramme, enregistrer le centre de case comme centre de cluster $c_j$, et mettre à zéro le voisinage $\pm N/(2K)$ (où $K$ est le nombre de points de fuite demandés).

4. **Affectation** : le segment $i$ appartient au cluster $j^* = \arg\min_j d_\odot(\theta_i, c_j)$, où la distance circulaire est

$$d_\odot(a, b) = \min\bigl(|a-b| \bmod 180°,\; 180° - |a-b| \bmod 180°\bigr) \in [0°, 90°].$$

---

## Estimation des points de fuite — RANSAC dans ℙ²

### Formulation du problème

Étant donné un cluster de $N$ segments de droite, trouver le point de fuite $\mathbf{v} \in \mathbb{P}^2$ le plus cohérent avec l'ensemble du cluster, en présence de bruit et de valeurs aberrantes.

### RANSAC (RANdom SAmple Consensus)

Répéter pour $T$ itérations :

1. Échantillonner 2 segments au hasard ; calculer leurs droites homogènes $\boldsymbol{\ell}_1, \boldsymbol{\ell}_2$.
2. Candidat VP : $\mathbf{v}_\mathrm{cand} = \boldsymbol{\ell}_1 \times \boldsymbol{\ell}_2$, normalisé à norme unitaire.
3. **Test d'inlier** : le segment $s_i$ est un inlier si

$$d_\angle(s_i, \mathbf{v}_\mathrm{cand}) < \varepsilon,$$

où $d_\angle$ est la distance angulaire entre la direction du segment et la direction de son milieu vers $\mathbf{v}_\mathrm{cand}$.

4. Garder le candidat avec le plus d'inliers.

### Métrique de distance angulaire

Pour un VP fini en $(v_x, v_y)$ :

$$d_\angle(s, \mathbf{v}) = \arccos\frac{|\Delta x_s \cdot (v_x - m_x) + \Delta y_s \cdot (v_y - m_y)|}{|\Delta \mathbf{s}| \cdot |\mathbf{v} - \mathbf{m}|},$$

où $(\Delta x_s, \Delta y_s)$ est la direction du segment et $(m_x, m_y)$ son milieu.

### Raffinement par SVD

Après RANSAC, l'ensemble des inliers $\{\boldsymbol{\ell}_i\}$ est raffiné en résolvant :

$$\min_{\mathbf{v},\, \|\mathbf{v}\|=1} \sum_{i \in \mathcal{I}} (\boldsymbol{\ell}_i^\top \mathbf{v})^2$$

La solution est le **vecteur singulier droit de la matrice $A$** (lignes = droites homogènes des inliers) correspondant à la plus petite valeur singulière, obtenu par décomposition SVD.

---

## Ligne d'horizon à partir des points de fuite

### Définition projective

Dans un appareil photo à sténopé, tous les points de fuite des droites 3D horizontales se trouvent sur la **ligne d'horizon** — la projection image du plan à l'infini restreint au plan de sol horizontal.

Étant donné deux points de fuite horizontaux $\mathbf{v}_1, \mathbf{v}_2 \in \mathbb{P}^2$ :

$$\boldsymbol{h} = \mathbf{v}_1 \times \mathbf{v}_2.$$

La droite normalisée $(a, b, c)$ satisfait $ax + by + c = 0$, donnant :

$$y_\mathrm{gauche} = -c/b, \qquad y_\mathrm{droite} = -(c + a \cdot w)/b,$$

où $w$ est la largeur de l'image.

### Hauteur de l'horizon et hauteur de la caméra

La fraction de la hauteur d'image à laquelle apparaît l'horizon encode l'**élévation de la caméra** :

- Horizon près du haut ($y_\mathrm{frac} < 0,30$) : caméra élevée au-dessus de la scène.
- Horizon au milieu ($0,30 \le y_\mathrm{frac} \le 0,70$) : caméra au niveau de la scène.
- Horizon près du bas ($y_\mathrm{frac} > 0,70$) : caméra sous la scène (vue de ver).

### Inclinaison de l'horizon

Un angle d'inclinaison non nul $\arctan\!\bigl((y_\mathrm{droite} - y_\mathrm{gauche}) / w\bigr)$ indique soit une caméra inclinée (roulis), soit une scène non planaire.

---

## Classification de la perspective et lecture géométrique

### Types de perspective

| Type | VPs | Description |
|------|-----|-------------|
| 1-point | 1 | Les lignes de profondeur convergent vers un VP central unique |
| 2-point | 2 | Vue oblique d'un coin de bâtiment ; deux VPs horizontaux, les verticales restent parallèles |
| 3-point | 3 | Caméra inclinée vers le haut ou le bas ; un VP zénithal ou nadiral s'ajoute aux deux VPs horizontaux |

### Estimation de la focale

La séparation des deux VPs horizontaux $d_\mathrm{VP}$ par rapport à la diagonale de l'image $d_\mathrm{img}$ fournit une classification approximative de l'objectif :

| Rapport $d_\mathrm{VP}/d_\mathrm{img}$ | Interprétation |
|-----------------------------------------|----------------|
| $< 1,5$ | Grand-angle — forte convergence |
| $1,5$ – $3,5$ | Objectif standard / normal |
| $> 3,5$ | Téléobjectif — faible convergence |

### Ratio d'inliers

Le ratio de segments inliers sur le total des segments par cluster fournit un **indicateur de confiance** pour chaque VP : un ratio élevé (> 70 %) indique une famille de droites parallèles nette et bien définie ; un ratio faible suggère du bruit, des lignes courbes, ou un décalage entre le nombre de VPs demandé et la structure réelle de la scène.
