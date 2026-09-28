# VeritasScan — Detecteur de deepfakes (interface web)

Application Django + HTML/CSS/JS pur permettant de deposer une video et
d'obtenir un verdict (authentique / manipulee) avec un niveau de
confiance, en francais, anglais et arabe.

## 1. Installation

```bash
python -m venv venv
source venv/bin/activate        # Windows : venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Configurer les secrets (.env)

```bash
cp .env.example .env
```

Ouvrez `.env` et changez au minimum `DJANGO_SECRET_KEY` (une chaine
aleatoire longue). Ce fichier `.env` n'est **jamais** commite dans git
(deja exclu via `.gitignore`) -- c'est la que va tout mot de passe ou
cle secrete, jamais dans le code source.

Par defaut, la base de donnees est **SQLite** : aucun mot de passe n'est
necessaire, rien d'autre a faire. Si vous voulez utiliser **MySQL** a la
place (par exemple si vous en avez deja un en local), ouvrez `.env` et
remplissez :

```
DB_ENGINE=mysql
DB_NAME=deepfake_db
DB_USER=root
DB_PASSWORD=votre-mot-de-passe-mysql
DB_HOST=localhost
DB_PORT=3306
```

Creez la base au prealable dans MySQL si elle n'existe pas encore :

```sql
CREATE DATABASE deepfake_db CHARACTER SET utf8mb4;
```

Le pilote `mysqlclient` (deja dans `requirements.txt`) necessite les
outils de compilation MySQL sur certains systemes. En cas d'erreur a
l'installation :
- **Ubuntu/Debian** : `sudo apt install default-libmysqlclient-dev build-essential pkg-config`
- **macOS** : `brew install mysql-client pkg-config`
- **Windows** : installez MySQL Connector/C, ou utilisez `pip install PyMySQL`
  a la place et ajoutez `import pymysql; pymysql.install_as_MySQLdb()`
  en haut de `config/__init__.py`.

Le mot de passe ne va **jamais** dans `settings.py` ni dans le code --
uniquement dans `.env`.

## 3. Modeles entraines

Les checkpoints (`.pt`) sont deja inclus dans `models/` :

```
models/
  effnet_b0_multidataset.pt        Profil "FaceForensics++"
  resnet18_multidataset.pt         Profil "FaceForensics++" (ensemble)
  effnet_b0_gray_multidataset.pt   Profil "FaceForensics++" (ensemble)
  effnet_b0_celebdf.pt             Profil "Celeb-DF v2"
  resnet18_celebdf_gray.pt         Profil "Celeb-DF v2" (ensemble)
```

Le site detecte automatiquement quels fichiers sont presents (voir
`config/settings.py`, `MODEL_PROFILES`) et active les profils
correspondants dans le selecteur de l'interface.

## 4. Initialiser la base de donnees (historique des analyses)

```bash
python manage.py migrate
```

## 5. Lancer le serveur

```bash
python manage.py runserver
```

Ouvrez http://127.0.0.1:8000/

## 6. (Optionnel) Compte admin pour consulter l'historique via /admin/

```bash
python manage.py createsuperuser
```

## Structure du projet

```
config/                  Configuration Django (settings, urls)
detector/
  ml/
    model_def.py          Architectures EfficientNet-B0 / ResNet18 (inference seule)
    inference.py          Extraction de visages (MTCNN) + prediction + agregation
  models.py                Historique des analyses (base de donnees)
  views.py                 Endpoints : page d'accueil, /api/analyze/, /api/history/, /api/status/
  templates/detector/       index.html (interface)
  static/detector/
    css/style.css           Feuille de style (theme sombre, RTL pris en charge)
    js/i18n.js               Dictionnaires de traduction FR/EN/AR
    js/app.js                 Logique frontend (upload, analyse, jauge, historique)
models/                   Checkpoints .pt (deja inclus, 2 profils : FaceForensics++ et Celeb-DF v2)
```

## Notes techniques

- Le seuil de decision (0.37 pour FaceForensics++, 0.5 pour Celeb-DF v2)
  n'est PAS applique cote serveur au moment de l'analyse : le serveur
  renvoie la probabilite brute, et le frontend calcule et affiche le
  verdict. Deplacer le curseur de seuil dans l'interface rejoue donc
  instantanement le verdict sans nouvel appel reseau.
- Les modeles sont charges une seule fois au premier appel (mis en cache
  en memoire), pas a chaque requete -- indispensable pour des temps de
  reponse raisonnables.
- Le detecteur de visages (MTCNN, via facenet-pytorch) et l'extraction de
  frames (frame_stride=15, max 25 frames par video) reproduisent
  exactement la logique utilisee pendant l'entrainement des modeles
  (voir predict_video.py du projet d'entrainement), pour que les
  predictions en production soient coherentes avec les resultats
  mesures dans le rapport.
- Un GPU (CUDA) est utilise automatiquement s'il est disponible, sinon
  le CPU est utilise (plus lent : quelques secondes a une minute par
  video selon sa longueur).
