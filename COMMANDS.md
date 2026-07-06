
## Docker

1. Open a terminal in the project folder.
2. Build the image.

```bash
docker build -t coordination-detector .
```

3. Generate `results.json`.


```bash
docker run --rm -v "%cd%:/app" coordination-detector -m src.cli --config configs/frozen_eval.yaml results --tier eval --output-dir outputs --results results.json
```

1. Validate the output.


```bash
docker run --rm -v "%cd%:/app" coordination-detector -m src.cli --config configs/frozen_eval.yaml validate-results --tier eval --results results.json
```


## Run tests

```bash
python -m pytest -q
```


