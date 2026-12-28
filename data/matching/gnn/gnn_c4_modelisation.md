# Modélisation Corrigée - Couche C4 GraphSAGE

## Projet

Partenariat Intelligent - Matching RRF - Couche relationnelle `C4`

Version mise à jour le **30 juillet 2026**.

## 1. Objectif

La couche `C4` ajoute un signal relationnel aux couches `C1`, `C2` et `C3`.

Elle doit répondre à cette question:

> Deux entreprises proches en contenu mais différentes par leur historique de partenariats doivent-elles être scorées différemment ?

Oui, mais uniquement comme signal complémentaire, expérimental, et jamais comme preuve métier réelle.

## 2. Décision d’architecture

Le graphe reste **homogène**:

- un seul type de nœud: `Entreprise`
- aucune offre n’est ajoutée comme nœud
- aucun graphe hétérogène n’est introduit

L’offre reste un pseudo-profil externe projeté dans l’espace latent.

## 3. Vérité relationnelle retenue

La vérité C4 ne vient que de:

- `data/matching/gnn/partnerships.json`

Elle ne vient plus de:

- `profiles[*].partnered_with`

Raison:

- `partnered_with` duplique en miroir des relations déjà représentées
- ces lignes gonflaient artificiellement le dataset
- elles créaient un faux total de `420` relations stockées

La distinction correcte est:

- **140 paires de partenariat typées** dans `partnerships.json`
- **280 lignes legacy `partnered_with`** bidirectionnelles et dupliquées

Seules les 140 paires typées doivent compter dans `C4`.

## 4. Unité positive d’apprentissage

L’unité positive n’est plus une ligne relationnelle dirigée.

L’unité positive est maintenant:

```text
une paire canonique non ordonnée d’entreprises
```

Chaque paire stocke:

- `company_a_id`
- `company_b_id`
- une collection de relations typées directionnelles
  - `distribution`
  - `sous_traitance`
  - `import`
  - `export`
  - `rd`
- une direction par relation
  - `a_to_b`
  - `b_to_a`
- une confiance
- une justification quand elle existe

Conséquence:

- une paire multi-label = **un seul positif BPR**

## 5. Message Passing

Le graphe de propagation conserve des transformations par type de relation.

Canaux retenus:

- 5 canaux typés observés
- 5 canaux inverses générés au runtime

Total attendu:

- **10 canaux**

Canaux exclus:

- `partnered_with`

Les directions métier restent préservées:

- `import` et `export` ne sont pas symétrisés
- les relations `a_to_b` et `b_to_a` ne sont pas fusionnées

## 6. Features de nœuds

Les nœuds d’entreprise gardent le même principe général:

- embedding texte `intfloat/multilingual-e5-base`
- secteur
- pays
- taille
- effectif
- chiffre d’affaires
- certifications
- codes NACE
- types de partenariat
- zones

Les priorités d’offre restent des signaux souples côté texte seulement.

## 7. Offre / Requête

L’offre n’entre jamais dans le graphe.

Elle est convertie en pseudo-profil via:

- `secteur`
- `nace`
- `certif`
- `zone`
- `taille`
- `partenaire`
- `partner_expectations` comme enrichissement textuel souple

Puis elle est projetée par un MLP dans le même espace latent que les embeddings d’entreprises.

## 8. Entraînement

### Positifs

- 140 paires canoniques typées sur les données actuelles

### Négatifs

- ratio `1:5`
- corruption d’une des deux extrémités de la paire
- exclusion de **toutes** les paires positives observées des pools négatifs

### Split

- `80%` train
- `10%` validation
- `10%` test

Le split se fait:

- par **paire canonique**
- jamais par ligne relationnelle

Exigence:

- zéro intersection de paires entre train, validation et test

### Graphe de propagation

Le message passing utilise:

- uniquement les paires du train

But:

- éviter toute fuite depuis validation/test

## 9. Scoring

Le score C4 brut reste un score de similarité dans l’espace latent:

```text
score_c4(offre, entreprise) = cos(z_offre, h_entreprise)
```

L’intégration produit reste:

- sans C4:
  - `C1 + C2` après `C3`
- avec C4:
  - score des survivants `C3` uniquement
  - RRF à trois rangs avec `k = 60`

## 10. Intégration produit

Règle produit:

- `C4` est `off` par défaut
- activation explicite seulement avec `MATCHING_C4_MODE=auto`

Obligations de communication:

- signaler que `C4` utilise des données synthétiques
- ne jamais présenter `C4` comme preuve métier réelle

## 11. Artefacts

Les artefacts C4 doivent porter une version de schéma explicite:

- `c4-pair-multilabel-v2`

Ils doivent être rejetés si:

- la version est absente ou différente
- le nombre de canaux n’est pas `10`
- le fingerprint des nœuds ne correspond pas

Les anciens artefacts `11` canaux doivent être refusés explicitement.

## 12. Résultats mesurés le 30 juillet 2026

Entraînement réel `e5-base`, CPU:

- nœuds alignés: `94`
  - `90` profils staged
  - `4` nœuds live-only isolés
- paires canoniques: `140`
- canaux: `10`
- split: `112 / 14 / 14`
- seed: `42`
- algorithmes PyTorch déterministes: activés
- meilleur epoch: `51`
- AUC test GraphSAGE: `0.6607`

Évaluation comparative:

- GraphSAGE
  - `AUC = 0.6607`
  - `Hits@10 = 0.2857`
  - `MRR = 0.1073`
- baseline feature-only
  - `AUC = 0.8286`
  - `Hits@10 = 0.6429`
  - `MRR = 0.1677`
  - `epochs = 21`
  - `meilleure BPR validation = 0.686830`

Conclusion honnête:

- deux évaluations lancées dans des processus Python distincts ont produit
  exactement les mêmes métriques
- GraphSAGE est inférieur au baseline sur les trois métriques suivies
- le signal graphe n’est **pas démontré** sur cet état du dataset synthétique
- C4 doit rester expérimental

## 13. Limites

- données synthétiques uniquement
- petit nombre de paires positives
- aucune paire multi-label n’existe encore dans les données staged, même si le code la supporte
- pas de preuve métier réelle sur des partenariats marocains observés
