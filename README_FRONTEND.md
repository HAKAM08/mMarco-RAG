# DocuMind AI

Interface React et TypeScript pour la recherche documentaire académique. L’application utilise FastAPI comme seule source de données.

## Démarrage avec PowerShell

Prérequis · Node.js compatible avec Vite 7 (20.19+ ou 22.12+) et l’environnement Python du projet.

Terminal 1, à la racine du dépôt :

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements_document_agent.txt -r requirements_indra_ocr.txt
.\.venv\Scripts\python.exe -m scripts.start_local_backend
```

Terminal 2, à la racine du dépôt :

```powershell
Set-Location frontend
npm.cmd ci
npm.cmd run dev -- --host localhost --port 5173 --strictPort
```

Ouvrez http://localhost:5173 et créez un compte. Utilisez ce même nom d’hôte pour la connexion et l’espace de travail. Vite transmet les requêtes à FastAPI via le préfixe `/api`. La vérification de session rétablit l’espace privé après un rechargement.

Le script cible le stockage local et configure l’origine de l’authentification avant de lancer FastAPI. Une instance déjà en cours doit être redémarrée pour recevoir cette configuration.

## Fonctions et contrats

| Écran | Routes FastAPI |
| --- | --- |
| Connexion et inscription | `GET /auth/csrf`, `POST /auth/register`, `POST /auth/login`, `GET /auth/me`, `POST /auth/logout` |
| Vue d’ensemble et état du système | `GET /system/status`, `GET /documents` |
| Bibliothèque | `GET /documents`, `POST /documents/upload` pour un PDF texte, `POST /documents/upload-ocr` pour une image ou un PDF numérisé |
| Recherche | `POST /search`, modes `bm25`, `vector_local`, `vector_atlas` et `hybrid` expérimental, avec `top_k` de 1 à 20 |
| Studio OCR | `POST /ocr/preview`, puis `POST /documents/upload-ocr` avec le fichier original |

- Les chiffres de la vue d’ensemble proviennent de l’inventaire. L’API fournit le nom, l’identifiant et le nombre de passages par document. Elle ne fournit ni dates d’indexation, ni pages individuelles, ni méthode d’extraction dans cet inventaire. Les détails d’indexation affichés proviennent des imports effectués pendant l’ouverture de l’application.
- La recherche affiche les passages retournés avec leur référence et leur page. L’historique reste en mémoire pendant la session de l’espace de travail et disparaît à la déconnexion ou au rechargement.
- Atlas exige un stockage MongoDB et un index vectoriel compatible configurés côté Python. Le vecteur local et les imports utilisent le checkpoint BiGRU du projet. Le Studio OCR utilise Indra pour reconnaître du texte et peut nécessiter le téléchargement initial de ses modèles.
- Le bouton d’indexation OCR renvoie le fichier original au serveur, qui relance la reconnaissance. L’aperçu est limité par l’API à cinq pages et 2 000 caractères par page.

## Vérification et hébergement

```powershell
Set-Location frontend
npm.cmd run typecheck
npm.cmd run lint
npm.cmd run test
npm.cmd run build
npm.cmd run preview
```

Le build produit `frontend/dist/`. Pour servir ces fichiers, configurez un hôte HTTPS avec un fallback vers `index.html` pour les routes React et un proxy de même origine qui transmet `/api/*` à FastAPI sans le préfixe. Définissez `AGENT_PUBLIC_ORIGIN` sur l’origine HTTPS exacte et `AGENT_AUTH_LOCAL_HTTP=0`. Le [rapport Phase 2.5](PHASE_2_5_AUTHENTICATION.md) décrit les cookies, le stockage privé et la récupération des documents historiques.
