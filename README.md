# AutoInspect AI

**Agent intelligent de contrôle qualité visuel des pièces de carrosserie automobile.**
On envoie une photo de portière, capot ou aile, et AutoInspect :

1. **segmente** chaque défaut au pixel près (YOLO26-seg) : *Dent, Scratch, Crack, Paint Flaking, Corrosion* ;
2. **détecte les anomalies inconnues** de façon non supervisée avec PatchCore ;
3. **explique** ses prédictions avec des cartes de chaleur Grad-CAM / LayerCAM / EigenCAM ;
4. **décide** du statut de la pièce : `CONFORME`, `NON_CONFORME` ou `MANUAL_REVIEW` ;
5. **trace** chaque contrôle en base MySQL, produit une fiche PDF et alimente un tableau de bord React.

```
┌────────────┐   ┌──────────────────────── FastAPI (backend/) ───────────────────────────┐
│  React UI  │──▶│ prétraitement → YOLO26-seg → PatchCore → Grad/LayerCAM → moteur décision│
│ (frontend/)│◀──│        │                                                 │             │
└────────────┘   │        └──────────── SQLAlchemy (MySQL / SQLite) ◀────────┘ PDF report  │
                 └──────────────────────────────────────────────────────────────────────────┘
        ml/scripts : conversion COCO→YOLO, fusion, QC masques, entraînement, évaluation, PatchCore
```

## Équipe et soutenance

- **Abdelkader Elassali** — objectifs du projet, démonstration, résultats et perspectives.
- **Aymen Sellag** — architecture du pipeline d’IA, explicabilité, détection d’anomalies et moteur de décision.
- **Fatima-Zahra Attoubi** — problématique du contrôle qualité visuel.

## Arborescence

```
backend/
  app/
    main.py                 # application FastAPI
    api/routes.py           # endpoints REST /api/v1/*
    core/config.py          # configuration (variables AUTOINSPECT_*)
    db/                     # modèles SQLAlchemy (Inspection, Defect) + session
    taxonomy.py             # 5 classes cibles + correspondances CarDD / Car Parts & Damages
    services/
      preprocessing.py      # décodage, débruitage bilatéral, letterbox 640×640
      segmentation.py       # YOLO-seg (Ultralytics) → boîtes, polygones, surfaces
      anomaly.py            # PatchCore (WideResNet50, coreset glouton k-center)
      xai.py                # Grad-CAM / LayerCAM / EigenCAM multi-échelle sur la tête YOLO
      decision.py           # moteur de décision
      reporting.py          # fiche d'inspection PDF (ReportLab)
      pipeline.py           # orchestration + mesures de temps
  tests/                    # pytest (moteur de décision, API, PatchCore)
frontend/                   # React + Vite + Recharts (inspection, tableau de bord, historique)
ml/
  configs/train.yaml        # hyperparamètres + augmentations (Mosaic, flip, rotation, HSV…)
  scripts/                  # pipeline données → entraînement → évaluation
weights/                    # poids entraînés (non versionnés)
docker-compose.yml          # MySQL + backend + frontend
```

## Démarrage rapide

### Avec Docker (MySQL inclus)

```bash
docker compose up --build
```

- Tableau de bord : http://localhost:8080
- Documentation de l'API (Swagger) : http://localhost:8000/docs

### En local (développement)

Backend (Python ≥ 3.10) :

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements-dev.txt
cd backend && uvicorn app.main:app --reload
```

SQLite est utilisé par défaut. Pour MySQL, définissez `AUTOINSPECT_DATABASE_URL=mysql+pymysql://user:pass@host:3306/autoinspect`. Les autres variables sont décrites dans `.env.example`.

Frontend (Node ≥ 18) :

```bash
cd frontend && npm install && npm run dev
```

L'interface tourne sur http://localhost:5173, et `/api` est redirigé vers `localhost:8000`.

Tests :

```bash
python -m pytest backend/tests ml/tests
```

> **Sans modèle entraîné**, l'API se rabat sur le modèle COCO générique `yolo26n-seg.pt`. Le pipeline complet tourne (XAI, décision, PDF, historique), mais aucune classe de défaut n'est détectée. La page *Modèles* du tableau de bord affiche un avertissement tant que `weights/autoinspect-seg.pt` est absent.

## Feuille de route : de la donnée au modèle

### Phase 1 : ingénierie des données

```bash
# CarDD (COCO) → YOLO-seg, une commande par split
python ml/scripts/coco_to_yolo.py --images data/raw/CarDD/CarDD_COCO/train2017 \
  --annotations data/raw/CarDD/CarDD_COCO/annotations/instances_train2017.json \
  --out data/yolo/cardd --split train --symlink
# (idem avec val2017 → --split val et test2017 → --split test, puis écrire data/yolo/cardd/data.yaml)

# Fusion avec "Car Parts and Car Damages" (Flaking, Corrosion) et harmonisation de la taxonomie
python ml/scripts/merge_datasets.py --source data/yolo/cardd \
  --source data/raw/car-parts-and-car-damages --out data/autoinspect

# Contrôle qualité des masques (polygones dégénérés, doublons, hors-cadre, distribution)
python ml/scripts/check_masks.py --data data/autoinspect/data.yaml --viz 20 --report reports/qc.json
```

Correspondance des classes (`backend/app/taxonomy.py`) :

| Source | Classe source | Classe cible |
|---|---|---|
| CarDD | dent / scratch / crack | dent / scratch / crack |
| CarDD | glass shatter, lamp broken, tire flat | *ignorées (hors carrosserie)* |
| Car Parts & Damages | flaking / corrosion (rust) | paint_flaking / corrosion |

### Phase 2 : entraînement (transfer learning COCO)

```bash
python ml/scripts/train.py --model yolo26n-seg.pt --device 0   # léger, CPU/edge
python ml/scripts/train.py --model yolo26s-seg.pt --device 0   # compromis précision/temps
python ml/scripts/train.py --model yolo26s-seg.pt --tune --iterations 30   # optimisation hyperparamètres
cp weights/autoinspect-yolo26s-seg.pt weights/autoinspect-seg.pt          # modèle servi par l'API
```

### Phase 3 : explicabilité et décision

- **PatchCore** : il s'entraîne sur des pièces **sans défaut** et calibre ses seuils sur un jeu sain disjoint.
  ```bash
  python ml/scripts/fit_patchcore.py --train data/good_parts/train --calib data/good_parts/val
  python ml/scripts/fit_patchcore.py --mvtec data/mvtec_ad/metal_nut --out weights/patchcore_mvtec.pt  # référence MVTec AD (AUROC)
  ```
- **XAI** : la carte est calculée sur les cartes de caractéristiques P3/P4/P5 qui alimentent la tête de segmentation, puis fusionnée et reprojetée sur l'image d'origine (sans le padding letterbox). La méthode se choisit par requête (`layercam` par défaut, plus précise sur les petits défauts). En cas d'échec du gradient, EigenCAM prend le relais.

### Phase 5 : validation expérimentale

```bash
python ml/scripts/evaluate.py --data data/autoinspect/data.yaml --split test --device 0 \
  --weights weights/autoinspect-yolo26n-seg.pt weights/autoinspect-yolo26s-seg.pt --pipeline-timing
```

Le script produit `reports/evaluation.md` et un fichier `reports/eval_<modèle>.json`. On y trouve :

- Precision, Recall, F1, mAP@50 et mAP@50-95 (boîtes et masques, par classe) ;
- IoU et Dice par masque, au niveau instance (appariement glouton, IoU ≥ 0,5) et au niveau sémantique ;
- le temps d'inférence moyen, p50 et p95 comparé aux cibles (< 200 ms GPU, < 800 ms CPU), plus le temps du pipeline complet avec XAI et PatchCore ;
- la matrice de confusion du moteur de décision au niveau pièce.

## Moteur de décision

Les seuils se règlent par variables d'environnement `AUTOINSPECT_DECISION_*`. Les règles s'appliquent dans cet ordre :

1. Une détection avec une confiance **< 0,40** est considérée comme du bruit et ignorée.
2. **NON_CONFORME** : au moins un défaut confirmé (confiance ≥ 0,65) d'une **classe critique** (`crack`, `corrosion`), **ou** une surface totale des défauts confirmés supérieure à la tolérance.
3. **MANUAL_REVIEW** : au moins une détection ambiguë (0,40 ≤ confiance < 0,65), **ou** une alerte PatchCore (`UNCERTAIN` ou `ANOMALY`).
4. **CONFORME** dans tous les autres cas : aucun défaut, ou seulement des défauts mineurs sous la tolérance.

Tolérance de surface = `max(MAX_AREA_PX, MAX_AREA_RATIO × surface image)`. La valeur par défaut est `max(50 px², 0,5 %)`.

Avec seulement 50 px² en absolu, la moindre rayure ferait rejeter une photo haute définition. La part relative adapte donc le seuil à la résolution. Pour revenir exactement à la règle du cahier des charges, mettez `MAX_AREA_RATIO=0`.

Un défaut critique confirmé fait rejeter la pièce même si une autre zone reste ambiguë, puisqu'une revue humaine n'y changerait rien. L'opérateur peut ensuite valider ou corriger le verdict (`PATCH /inspections/{id}/review`). Sa décision prime dans les statistiques.

## API REST (`/api/v1`)

| Méthode | Endpoint | Rôle |
|---|---|---|
| POST | `/inspect` | Pipeline complet : segmentation, PatchCore, XAI, décision, enregistrement en base. Multipart : `file`, `part_type`, `part_reference`, `operator`, `xai_method` |
| POST | `/segment` | Masques et boîtes uniquement (`?with_overlay=true` pour l'image annotée) |
| POST | `/explain` | Carte Grad-CAM / LayerCAM en JPEG (`?method=gradcam&class_id=2&output=overlay\|heatmap`) |
| GET | `/inspections` | Historique filtrable (`verdict`, `part_type`, `part_reference`, `defect_class`, `date_from`, `date_to`, `limit`, `offset`) |
| GET | `/inspections/{id}` | Détail d'une inspection |
| GET | `/inspections/{id}/images/{original\|overlay\|heatmap\|anomaly}` | Images générées |
| GET | `/inspections/{id}/report.pdf` | Fiche d'inspection PDF |
| PATCH | `/inspections/{id}/review` | Validation opérateur |
| DELETE | `/inspections/{id}` | Suppression |
| GET | `/statistics` | Taux de rejet, de revue et de conformité, répartition des défauts, tendance journalière, résultats par type de pièce, latences |
| GET | `/model/info`, `/taxonomy`, `/health` | État des modèles et configuration |

Exemple :

```bash
curl -F file=@capot.jpg -F part_type=capot -F part_reference=CAP-0042 \
  http://localhost:8000/api/v1/inspect | jq '.verdict, .decision.reasons'
```

## Jeux de données

Les jeux de données ne sont pas fournis dans ce dépôt. Téléchargez-les auprès de leurs sources et respectez leurs licences :

- **CarDD** : jeu principal, environ 4 000 images et plus de 9 000 instances annotées en COCO ;
- **Car Parts and Car Damages** : 1 812 images, utilisé pour les classes *flaking* et *corrosion* ;
- **MVTec AD** : sert de référence pour calibrer PatchCore.
