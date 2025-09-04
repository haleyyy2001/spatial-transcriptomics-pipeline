# Installation Guide

## System Requirements

- **Operating System**: Linux, macOS, or Windows
- **Python**: 3.8 or higher
- **RAM**: 16GB+ recommended for full analysis
- **Storage**: 10GB+ free space
- **GPU**: Optional, for accelerated computation

## Installation Options

### Option 1: Docker (Recommended)

The easiest way to get started is using Docker, which handles all dependencies automatically.

```bash
# Clone the repository
git clone https://github.com/haleyyy2001/spatial-transcriptomics-pipeline.git
cd spatial-transcriptomics-pipeline

# Build and run with Docker Compose
docker-compose up -d

# Access Jupyter notebook at http://localhost:8888
# Access dashboard at http://localhost:8080
```

### Option 2: Local Installation

#### Prerequisites

First, ensure you have Python 3.8+ installed:

```bash
python --version  # Should be 3.8+
```

#### Install System Dependencies

**On Ubuntu/Debian:**
```bash
sudo apt-get update
sudo apt-get install -y gcc g++ libhdf5-dev libigraph0-dev pkg-config
```

**On macOS:**
```bash
# Install Homebrew if not already installed
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Install dependencies
brew install hdf5 igraph pkg-config
```

**On Windows:**
```bash
# Use conda to install dependencies
conda install -c conda-forge hdf5 python-igraph
```

#### Install Python Package

```bash
# Clone repository
git clone https://github.com/haleyyy2001/spatial-transcriptomics-pipeline.git
cd spatial-transcriptomics-pipeline

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\\Scripts\\activate

# Install dependencies
pip install -r requirements.txt
```

### Option 3: Conda Environment

```bash
# Clone repository
git clone https://github.com/haleyyy2001/spatial-transcriptomics-pipeline.git
cd spatial-transcriptomics-pipeline

# Create conda environment
conda create -n spatial-analysis python=3.9
conda activate spatial-analysis

# Install dependencies
conda install -c conda-forge -c bioconda scanpy pandas scikit-learn matplotlib seaborn
pip install -r requirements.txt
```

## Verify Installation

Test your installation by running:

```bash
# Test basic functionality
python scripts/run_full_analysis.py --help

# Test import of key modules
python -c "import scanpy; import pandas; import sklearn; print('✅ Installation successful!')"
```

## Data Setup

### Input Data Format

The pipeline expects 10x Visium spatial transcriptomics data in the standard format:

```
data/
├── sample1/
│   └── outs/
│       ├── spatial/
│       │   ├── tissue_positions.csv
│       │   ├── scalefactors_json.json
│       │   └── tissue_hires_image.png
│       └── filtered_feature_bc_matrix/
│           ├── barcodes.tsv.gz
│           ├── features.tsv.gz
│           └── matrix.mtx.gz
```

### Sample Data

For testing, you can download sample data:

```bash
# Download sample spatial transcriptomics data
wget https://example.com/sample_spatial_data.tar.gz
tar -xzf sample_spatial_data.tar.gz -C data/
```

## Configuration

Copy and customize the configuration file:

```bash
cp config/analysis_config.yaml config/my_analysis.yaml
# Edit my_analysis.yaml with your specific parameters
```

Key configuration sections:
- **Data paths**: Update paths to your data
- **Sample information**: Specify control vs treatment samples  
- **Analysis parameters**: Clustering resolutions, ML parameters
- **Output settings**: Results directory, visualization options

## Troubleshooting

### Common Issues

**1. ImportError: No module named 'igraph'**
```bash
# Install python-igraph
pip install python-igraph
# Or with conda
conda install -c conda-forge python-igraph
```

**2. HDF5 library errors**
```bash
# Reinstall h5py with proper HDF5 linking
pip uninstall h5py
pip install --no-binary=h5py h5py
```

**3. Memory errors during analysis**
- Reduce the number of samples processed simultaneously
- Use a machine with more RAM (16GB+ recommended)
- Enable data chunking in configuration

**4. Slow performance**
- Enable parallel processing: set `n_jobs: -1` in config
- Use SSD storage for faster I/O
- Consider using a GPU-enabled environment

### Getting Help

If you encounter issues:

1. **Check the logs**: Look at the log files generated during analysis
2. **Search issues**: Check [GitHub Issues](https://github.com/haleyyy2001/spatial-transcriptomics-pipeline/issues)
3. **Create an issue**: Provide error logs and system information

## Next Steps

After successful installation:

1. **Read the [Usage Guide](usage.md)** for detailed analysis instructions
2. **Explore the [Notebooks](../notebooks/)** for interactive examples  
3. **Check the [API Reference](api_reference.md)** for detailed documentation

## Development Installation

For contributors who want to modify the code:

```bash
# Clone with development dependencies
git clone https://github.com/haleyyy2001/spatial-transcriptomics-pipeline.git
cd spatial-transcriptomics-pipeline

# Install in development mode
pip install -e .
pip install -r requirements-dev.txt

# Install pre-commit hooks
pre-commit install

# Run tests
pytest tests/
```