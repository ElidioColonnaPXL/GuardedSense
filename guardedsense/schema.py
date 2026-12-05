MODEL_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["id", "title", "status", "task", "domain", "algorithm", "dataset", "summary", "report_split", "primary_metric"],
    "properties": {
        "id": {"type": "string", "pattern": r"^GS-\d{4}$"},
        "title": {"type": "string", "minLength": 5},
        "summary": {"type": "string", "minLength": 10},
        "status": {"enum": ["experimental", "stable", "deprecated"]},
        "task": {"enum": ["binary", "multiclass"]},
        "domain": {"enum": ["email", "network", "malware", "web", "identity", "endpoint", "threat-intel", "other"]},
        "algorithm": {"type": "string"},
        "dataset": {"type": "string"},
        "report_split": {"type": "string"},
        "primary_metric": {
            "enum": [
                "accuracy", "balanced_accuracy", "mcc", "f1_macro", "f1_weighted",
                "precision_macro", "recall_macro", "roc_auc", "average_precision",
            ]
        },
        "attack": {
            "type": "array",
            "items": {"type": "string", "pattern": r"^T\d{4}(\.\d{3})?$"},
            "description": "ATT&CK techniques the model helps detect",
        },
        "source": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "course": {"type": "string"},
                "certification": {"type": "string"},
                "url": {"type": "string"},
            },
        },
        "notebooks": {"type": "array", "items": {"type": "string"}},
        "tags": {"type": "array", "items": {"type": "string"}},
    },
}

DATASET_SCHEMA = {
    "type": "object",
    "required": ["title", "files"],
    "properties": {
        "title": {"type": "string"},
        "homepage": {"type": "string"},
        "licence": {"type": "string"},
        "notes": {"type": "string"},
        "manual": {"type": "boolean"},
        "files": {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["name", "sha256"],
                "properties": {
                    "name": {"type": "string"},
                    "url": {"type": "string"},
                    "member": {"type": "string"},
                    "sha256": {"type": "string", "pattern": "^[0-9a-f]{64}$"},
                },
            },
        },
    },
}
