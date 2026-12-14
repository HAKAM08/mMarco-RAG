# Démonstration PFA · DocuMind AI

Utiliser une instance locale et un compte jetable. Les exemples proviennent du document synthétique de la phase 9.

## Préparer l’environnement

1. Démarrer Ollama avec `OLLAMA_NO_CLOUD=1`, FastAPI avec `HF_HUB_OFFLINE=1` et Vite selon le [rapport Phase 10](PHASE_10_AI_RESEARCH_LAB.md).
2. Créer le compte local de démonstration. Récupérer son UUID via `GET /api/auth/me` dans la session authentifiée. Configurer `AGENT_RESEARCH_ENABLED=1` et `AGENT_RESEARCH_USER_IDS` avec cet UUID côté serveur, puis relancer FastAPI avec le même répertoire de données. Un compte inscrit ordinaire ne reçoit aucun droit automatiquement.
3. Créer le PDF de démonstration depuis la racine du dépôt.

```powershell
.venv\Scripts\python.exe -c "from pathlib import Path; from scripts.evaluate_phase9 import fixture; Path('data/app/phase10-demo.pdf').write_bytes(fixture())"
```

## Montrer le parcours utilisateur

1. Se connecter et importer le PDF depuis **Bibliothèque** avec **Analyse par page · Texte et OCR**. Ouvrir le détail d’extraction. La page 4 est un scan, la page 5 est mixte et la page 7 est vide.
2. Ouvrir **Recherche → Assistant conversationnel**. Sélectionner le document, choisir le niveau détaillé et demander « Quelle est la pression étalon du capteur A17 ? ». Vérifier la valeur de 42 kPa dans la source avant de la citer oralement.
3. Poser une question de suivi, par exemple « Et à quelle heure faut-il vérifier le débit ? ». Demander une expansion et expliquer que la génération peut s’abstenir si les preuves supplémentaires manquent.
4. Cliquer sur une citation et vérifier la génération et la page physique de l’original. Essayer une question hors périmètre pour observer l’abstention.
5. Dans les contrôles avancés, lancer explicitement la réindexation compacte V7 pour ce seul document. Afficher le mode effectif et le repli éventuel.

## Montrer le parcours scientifique

1. Ouvrir **Laboratoire IA → Expériences**. Afficher les deux graines de la phase 7 et distinguer les checkpoints supervisés et distillés. Les rapports historiques, le développement de remplacement et le corpus synthétique sont affichés séparément.
2. Dans **Comparaison**, sélectionner le PDF et reprendre la question A17. Comparer rangs, latences et espaces compatibles. Un score de recherche est un signal de classement.
3. Depuis un passage de la page 4, sélectionner **Évaluer l’OCR**. Saisir la transcription indépendante fournie par le texte source de construction du PDF.

   > Étalonnage du capteur A17. La pression étalon est 42 kPa. Vérifier le débit à 08:30.

4. Préparer une annotation à partir d’un extrait vérifié et l’enregistrer en **Développement**. Après revue humaine, expliquer la création d’une version gelée par empreinte et la séparation du jeu final. Les validations synthétiques de ce guide ne constituent pas une évaluation finale.
5. Ouvrir **Observabilité**. Présenter les états des services, les encodeurs présents et les latences locales collectées depuis le démarrage.

Les parcours HTTP de la version locale ont été vérifiés indépendamment. La répétition de ce déroulé à l’écran reste une vérification manuelle.
