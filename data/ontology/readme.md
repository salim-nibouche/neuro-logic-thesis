
## Licences & References

The raw data (in the folder `raw/`) used in this project was obtained from the OAEI Anatomy benchmark (Bodenreider et al., 2005), France Travail's ROME API, the European Commission's ESCO classification, and the English WordNet 2023.

* Anatomy Dataset:
  This project uses the [OAEI Anatomy](https://oaei.ontologymatching.org/) dataset, which incorporates data from the [Adult Mouse Anatomy Ontology](http://obofoundry.org) (Mouse Genome Informatics, licensed under [CC BY 4.0](https://creativecommons.org)) and the [NCI Thesaurus](https://nih.gov) (National Cancer Institute, licensed under [CC BY 4.0](https://creativecommons.org)).
  * OAEI. *Ontology Alignment Evaluation Initiative*. Available at: [https://oaei.ontologymatching.org/](https://oaei.ontologymatching.org/)
  * Bodenreider, O., Hayamizu, T. F., Ringwald, M., De Coronado, S., & Zhang, S. (2005). Of mice and men: Aligning mouse and human anatomies. In *AMIA Annual Symposium Proceedings* (Vol. 2005, p. 61).
* ESCO Ontology:
  This project uses data from the [European Skills, Competences, Qualifications and Occupations (ESCO)](https://esco.ec.europa.eu) classification (Version 1.0.8) by the European Commission, licensed under [CC BY 4.0](https://creativecommons.org).
  * European Commission. *European Skills, Competences, and Occupations – ESCO*. Available at: [https://esco.ec.europa.eu](https://esco.ec.europa.eu)
* ROME Ontology:
  This project incorporates data from the [Répertoire Opérationnel des Métiers et des Emplois (ROME 4.0)](https://francetravail.fr) (Version 4.0 ; 2023) by France Travail, licensed under the [French Open Licence (Licence Ouverte 2.0)](https://www.justice.gouv.fr/sites/default/files/2023-04/ETALAB-Licence-Ouverte-v2.0.pdf).
  * France Travail. *Répertoire Opérationnel des Métiers et des Emplois – ROME*. Available at: URL-1: [https://francetravail.io/data/api/rome-4-0-metiers](https://francetravail.io/data/api/rome-4-0-metiers); URL-2: [https://francetravail.io/data/api/rome-4-0-competences](https://francetravail.io/data/api/rome-4-0-competences)
* English WordNet 2023:
  This project uses data from the [Open English WordNet](https://en-word.net) lexical database (English WordNet 2023 Edition) by the Open English WordNet Team (derived from Princeton WordNet), licensed under [CC BY 4.0](https://creativecommons.org) and the [Princeton WordNet License](https://wordnet.princeton.edu/license-and-commercial-use).
  * John P. McCrae, Alexandre Rademaker, Francis Bond, Ewa Rudnicka, and Christiane Fellbaum (2019). *English WordNet 2019 – An Open-Source WordNet for English*. In Proceedings of the 10th Global WordNet Conference (GWC 2019), pp. 245–252. Available at: [https://aclanthology.org/2019.gwc-1.31/](https://aclanthology.org/2019.gwc-1.31/)
  * Available for download at: [https://en-word.net/downloads](https://en-word.net/downloads)

---

## Processed Datasets

The `.parquet` data files in this folder have been computed by processing and merging the datasets listed above. 
* The files of the form `anatomy_*` encode the Anatomy dataset, while the files of the form `job_*` regroup the ESCO and ROME ontologies (labels have been translated to english from french, using the [Googletrans](https://pypi.org/project/googletrans/) package).
* The files of the form `*.v.parquet` contain the node data, the files of the form `*.e.parquet` contain the edge data, and the files of the form `*.a.parquet` contain the ground truth alignment couples.
* The files of the form `*_ngram.*` correspond to an ontology enrichment by n-grams, while the files of the form `*_wordnet.*` correspond to an ontology enrichment by WordNet.
