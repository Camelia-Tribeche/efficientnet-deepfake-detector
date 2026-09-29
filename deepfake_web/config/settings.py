"""
Configuration Django pour le site de detection de deepfakes.
"""
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")  # charge .env s'il existe (jamais commite dans git)

SECRET_KEY = os.environ.get("DJANGO_SECRET_KEY", "changez-cette-cle-avant-la-mise-en-production")

DEBUG = os.environ.get("DJANGO_DEBUG", "True") == "True"

ALLOWED_HOSTS = os.environ.get("DJANGO_ALLOWED_HOSTS", "*").split(",")

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "detector",
]

MIDDLEWARE = [
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "config.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "config.wsgi.application"

DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": BASE_DIR / "db.sqlite3",
    }
}

# Pour passer a MySQL (optionnel) : renseignez ces variables dans .env
# (DB_ENGINE=mysql), puis relancez. Le mot de passe ne va JAMAIS dans
# settings.py ni dans le code -- uniquement dans .env (jamais commite,
# voir .gitignore).
if os.environ.get("DB_ENGINE") == "mysql":
    DATABASES["default"] = {
        "ENGINE": "django.db.backends.mysql",
        "NAME": os.environ["DB_NAME"],
        "USER": os.environ["DB_USER"],
        "PASSWORD": os.environ["DB_PASSWORD"],
        "HOST": os.environ.get("DB_HOST", "localhost"),
        "PORT": os.environ.get("DB_PORT", "3306"),
        "OPTIONS": {"charset": "utf8mb4"},
    }
elif os.environ.get("DB_ENGINE") == "postgres":
    DATABASES["default"] = {
        "ENGINE": "django.db.backends.postgresql",
        "NAME": os.environ["DB_NAME"],
        "USER": os.environ["DB_USER"],
        "PASSWORD": os.environ["DB_PASSWORD"],
        "HOST": os.environ.get("DB_HOST", "localhost"),
        "PORT": os.environ.get("DB_PORT", "5432"),
    }

AUTH_PASSWORD_VALIDATORS = []

LANGUAGE_CODE = "fr"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "static/"
STATICFILES_DIRS = [BASE_DIR / "detector" / "static"]

MEDIA_URL = "/media/"
MEDIA_ROOT = BASE_DIR / "media"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# -----------------------------------------------------------------------
# Profils de detection
# -----------------------------------------------------------------------
# Deux profils entraines avec la meme recette (degel progressif, LR
# discriminatif, batching video-aware, label smoothing) mais sur des
# datasets differents. Chaque profil a son propre ensemble de modeles
# et son propre seuil de decision optimal.
MODELS_DIR = BASE_DIR / "models"

MODEL_PROFILES = {
    "faceforensics": {
        "label": "FaceForensics++ (multi-dataset)",
        # Seuil optimal mesure sur validation pour EfficientNet-B0 multi-dataset.
        "default_threshold": 0.37,
        # Memes parametres d'extraction qu'a l'entrainement FF++.
        "frame_stride": 15,
        "max_frames": 25,
        "checkpoints": [
            {"path": MODELS_DIR / "effnet_b0_multidataset.pt", "display_name": "EfficientNet-B0 (RGB)"},
            {"path": MODELS_DIR / "resnet18_multidataset.pt", "display_name": "ResNet18 (RGB)"},
            {"path": MODELS_DIR / "effnet_b0_gray_multidataset.pt", "display_name": "EfficientNet-B0 (gris)"},
        ],
    },
    "celebdf": {
        "label": "Celeb-DF v2",
        # Valeur intermediaire entre les seuils optimaux mesures sur validation
        # pour les deux modeles (0.12 EfficientNet-B0 RGB, 0.15 ResNet18 gris).
        "default_threshold": 0.13,
        # Memes parametres d'extraction qu'a l'entrainement Celeb-DF.
        "frame_stride": 30,
        "max_frames": 15,
        "checkpoints": [
            {"path": MODELS_DIR / "effnet_b0_celebdf.pt", "display_name": "EfficientNet-B0 (RGB)"},
            {"path": MODELS_DIR / "resnet18_celebdf_gray.pt", "display_name": "ResNet18 (gris)"},
        ],
    },
}

DEFAULT_PROFILE = "faceforensics"

MAX_UPLOAD_SIZE_BYTES = 200 * 1024 * 1024  # 200 Mo
