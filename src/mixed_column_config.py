# Original mixed dataset column assignments
mixed_column_config = {
    "Abalone": {
        "categorical": [0],
        "numerical": list(range(1, 8))
    },
    "Adult": {
        "categorical": [1, 3, 5, 6, 7, 8, 9, 13],
        "numerical": [0, 2, 4, 10, 11, 12]
    },
    "Aheart": {
        "categorical": [4],
        "numerical": [0, 1, 2, 3, 5, 6, 7, 8]
    },
    "CREDIT": {
        "categorical": [0, 3, 4, 5, 6, 8, 9, 11, 12],
        "numerical": [1, 2, 7, 10, 13, 14]
    },
    "KDD": {
        "categorical": [1, 2, 3],
        "numerical": [0] + list(range(4, 41))
    }
}
