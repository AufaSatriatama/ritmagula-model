# Third-party data and model notices

This repository contains code and local manifests, not redistributable raw datasets.
Users must review each upstream license before downloading or deploying artifacts.

- **UECFoodPixComplete** — provided for research use by the University of
  Electro-Communications. The project marks artifacts derived from it as
  noncommercial. Source: https://mm.cs.uec.ac.jp/uecfoodpix/
- **In-TFK professional subset** — cited by DOI 10.1186/s40537-023-00728-1 and
  obtained through the Kaggle transport `arizbw/traditional-food-knowledge-of-indonesia`
  (version 3), which declares CC BY-SA 4.0. The archive is used locally for training
  and is not redistributed by this repository. The paper's Dropbox links were
  deleted when checked; the 1.020-image smartphone subset is not present in the
  transport archive.
- **Indonesian Food Image v1** — CC BY 4.0, DOI 10.17632/vtjd68bmwt.1. Attribution
  and the dataset article remain required.
- **CGMacros v1.0.0** — CC BY-NC-SA 4.0, DOI 10.13026/8teq-qw13. Any derived
  artifact remains noncommercial and share-alike as applicable.
- **Nutrition5k** — CC BY 4.0. The local initialization checkpoint is attributed to
  its publisher/model card and is not a substitute for reviewing the upstream terms.
- **Tabel Komposisi Pangan Indonesia 2020** — official Ministry of Health
  publication used as a post-confirmation nutrition reference. The repository stores
  provenance/checksum metadata; redistribution rights are not asserted and operators
  must review the official terms before distributing the PDF or derived catalog.
- **NHANES 2011–2014** — United States government public-use data; cite NCHS and
  follow NHANES analytic guidance.

Every RitmaGula artifact in this release sets both `clinical_use_allowed=false` and
`commercial_use_allowed=false`. This notice is informational and not legal advice.
