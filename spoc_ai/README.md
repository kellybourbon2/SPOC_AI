# ReviewLens

ReviewLens transforme un lot d'avis clients en aperçu du sentiment et des thèmes à
examiner. L'application est pensée pour une démonstration courte et reproductible :
elle comprend un jeu d'exemple synthétique, accepte des CSV et exporte les résultats.

## Choix techniques

- **Sentiment** : modèle multilingue pré-entraîné
  [`nlptown/bert-base-multilingual-uncased-sentiment`](https://huggingface.co/nlptown/bert-base-multilingual-uncased-sentiment),
  qui prédit une note de 1 à 5 étoiles. ReviewLens regroupe 1–2 en négatif, 3 en
  neutre et 4–5 en positif.
- **Thèmes** : TF-IDF avec unigrammes/bigrammes, puis NMF
  (`scikit-learn`). Les thèmes sont des mots-clés exploratoires, sans étiquette
  métier garantie.
- **Interface locale** : Streamlit, avec graphique Plotly.
- **Interface statique** : JavaScript, publiable sur GitHub Pages et exécutée
  dans le navigateur.
- **Données de démonstration** : `data/sample_reviews.csv` contient des avis
  synthétiques rédigés pour ce projet, et non des données clients réelles.

Les avis sont traités localement par le modèle après son téléchargement. Le
téléchargement initial nécessite une connexion Internet ; aucune clé d'API
d'inférence n'est nécessaire. Le modèle est destiné à des avis textuels
multilingues, mais la qualité peut varier selon la langue et le contexte.

## Version GitHub Pages

Le dossier contient aussi une version statique, publiée par GitHub Actions sur
GitHub Pages depuis `spoc_ai/`. Elle reprend l’analyse dans le navigateur :
import CSV, prédictions de sentiment, thèmes exploratoires, tableau et export.
Pour activer la publication, vérifier que GitHub Pages utilise **GitHub Actions**
dans les paramètres du dépôt. Après un push sur `main`, le workflow
`../.github/workflows/deploy-reviewlens.yml` publie le site à
`https://kellybourbon2.github.io/SPOC_AI/`.

La version Pages ne lance pas Python, Streamlit, PyTorch ou scikit-learn. Le
modèle ONNX compatible avec Transformers.js est téléchargé depuis Hugging Face
et l’inférence s’exécute dans le navigateur. Les poids quantifiés font environ
169 Mo et nécessitent une connexion Internet lors du premier chargement. Les avis
et CSV restent sur l’appareil ; seuls le code de la bibliothèque et les fichiers
du modèle sont récupérés depuis leurs fournisseurs. Les thèmes de cette version sont des
regroupements locaux de mots-clés et ne reproduisent pas exactement TF-IDF + NMF.

Pour tester le site statique localement, ouvrir `index.html` via un serveur HTTP
local plutôt qu’en `file://` (les modules JavaScript sont bloqués dans ce mode).
Par exemple, dans un terminal ouvert depuis `spoc_ai/` :

```bash
python -m http.server 8000
```

Puis ouvrir `http://localhost:8000` dans le navigateur. La version Streamlit
ci-dessous reste disponible pour tester le modèle PyTorch et l’algorithme NMF
d’origine.

## Installation et lancement sous Windows

Depuis la racine du dépôt sous Linux ou macOS, installez les dépendances dans
l’environnement Python actif puis démarrez Streamlit ainsi :

```bash
python -m pip install -r spoc_ai/requirements.txt
python -m streamlit run spoc_ai/app.py
```

1. Décompresser le dossier du projet. Installer Python 3.12 depuis
   [python.org](https://www.python.org/downloads/) si nécessaire, en cochant
   **Add Python to PATH**. Fermer puis rouvrir PowerShell après l'installation.
   Python 3.10 ou 3.11 convient également.
2. Dans PowerShell, se placer dans le dossier décompressé et vérifier Python :

```powershell
cd "C:\chemin\vers\spoc ai"
python --version
```

Remplacer le chemin par celui du dossier sur votre ordinateur. Si `python`
n'est pas reconnu, vérifier l'installation et le PATH avant de continuer.

3. Créer un environnement virtuel et installer toutes les dépendances :

```powershell
python -m venv .venv
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Ces commandes utilisent directement Python de l'environnement virtuel : il n'est
pas nécessaire d'activer celui-ci ni de modifier la politique PowerShell.

4. Lancer l'application :

```powershell
python -m streamlit run app.py
```

Ouvrir l'adresse locale affichée dans le terminal si le navigateur ne s'ouvre
pas automatiquement. Choisir **Exemple intégré**, puis cliquer sur **Analyser
les avis**. Le premier clic télécharge le modèle et peut prendre quelques
minutes. Ensuite, Streamlit le conserve en cache pour la session. Vérifier le
graphique, les thèmes, le tableau et le téléchargement CSV.

Pour arrêter l'application, revenir dans le terminal et appuyer sur `Ctrl+C`.
Les lancements suivants nécessitent seulement la commande de l'étape 4.
En cas d'erreur de certificat ou de téléchargement du modèle sur un réseau
d'entreprise, contacter le support informatique ; ne pas désactiver la
vérification des certificats.

## Utiliser un autre jeu d'avis

Importer un CSV qui contient une colonne `review`, avec un avis par ligne. Les
autres colonnes (par exemple `review_id` ou `product`) sont conservées dans
l'export. Le prototype accepte jusqu'à 1 000 avis par analyse et ignore les
lignes dont le texte est vide.

## Vérifications

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Les neuf tests doivent se terminer par `OK`. Ils ne téléchargent pas le modèle
d'analyse de sentiment et ne remplacent pas une vérification de bout en bout
dans l'application.

## Reproductibilité et limites

- `requirements.txt` liste les dépendances nécessaires ; Python 3.10–3.12 est
  recommandé pour la disponibilité des versions PyTorch.
- La découverte de thèmes utilise une graine fixe (`random_state=42`).
- La prédiction est une aide à l'exploration, pas une mesure parfaite de
  satisfaction. Vérifier les résultats sur des avis annotés du domaine avant
  toute décision opérationnelle.
- Ne pas importer de données personnelles ou confidentielles dans la démo.

## Sources et outils à citer dans le rendu

- Modèle et fiche technique : Hugging Face,
  `nlptown/bert-base-multilingual-uncased-sentiment`.
- Bibliothèques : Streamlit, pandas, scikit-learn, Plotly, Transformers et PyTorch
  (versions installées à consigner avec `pip freeze` lors du rendu final).
- Données : jeu synthétique créé pour la démonstration (`data/sample_reviews.csv`).
- Dans votre rapport, consignez les prompts réellement utilisés avec ChatGPT,
  Copilot ou tout autre outil d'assistance. N'inventez pas de prompts après coup.
