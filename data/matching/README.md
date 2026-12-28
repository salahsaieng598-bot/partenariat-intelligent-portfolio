# Matching Dataset Fixtures

Ce dossier contient les fixtures locales du pipeline Matching v1.

## Stratégie hybride

- priorité aux profils réels lorsqu'un jeu de données réutilisable, conforme et juridiquement exploitable est disponible
- profils synthétiques utilisés uniquement pour compléter la couverture manquante
- schéma JSON unique conservé pour permettre de remplacer progressivement les profils synthétiques par des profils réels

## État actuel de Step 1

Aucun fichier de profils réels réutilisable n'a été identifié dans le dépôt au moment de la préparation de Step 1. Le fichier `profiles_fixtures.json` contient donc uniquement des profils synthétiques complémentaires.

Pour éviter toute ambiguïté :
- les noms d'organisation de cette version se terminent par `Exemple`
- les descriptions mentionnent explicitement qu'il s'agit de profils synthétiques
- le schéma reste strictement aligné sur la section 5 de `matching_pipeline_spec.md`

## Couverture actuelle

- 55 profils au total
- 11 secteurs cibles couverts avec 5 profils par secteur
- 10 zones cibles couvertes avec plusieurs occurrences chacune
- certifications variées : ISO 9001, ISO 14001, ISO 27001, ISO 45001, Halal certification, CE marking, Bureau Veritas

Quand des profils réels validés seront disponibles, ils devront conserver exactement le même schéma JSON et remplacer en priorité les profils synthétiques sur les zones ou secteurs déjà couverts.
