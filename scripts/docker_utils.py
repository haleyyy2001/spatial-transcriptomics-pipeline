#!/usr/bin/env python3
"""
Docker utilities for spatial transcriptomics pipeline management
"""
import subprocess
import sys
import time
import argparse
from pathlib import Path


def run_command(command, check=True):
    """Run shell command with proper error handling"""
    print(f"Running: {command}")
    try:
        result = subprocess.run(command, shell=True, check=check, 
                              capture_output=True, text=True)
        if result.stdout:
            print(result.stdout)
        return result
    except subprocess.CalledProcessError as e:
        print(f"Error running command: {e}")
        if e.stderr:
            print(f"Error output: {e.stderr}")
        return e


def build_containers():
    """Build all Docker containers"""
    print("🏗️  Building spatial transcriptomics containers...")
    
    commands = [
        "docker-compose build --no-cache",
        "docker image prune -f"
    ]
    
    for cmd in commands:
        result = run_command(cmd)
        if isinstance(result, subprocess.CalledProcessError):
            return False
    
    print("✅ Build completed successfully!")
    return True


def start_services():
    """Start all services"""
    print("🚀 Starting spatial transcriptomics services...")
    
    # Create necessary directories
    dirs = ['results', 'output', 'logs', 'notebooks']
    for dir_name in dirs:
        Path(dir_name).mkdir(exist_ok=True)
    
    result = run_command("docker-compose up -d")
    if isinstance(result, subprocess.CalledProcessError):
        return False
    
    print("⏳ Waiting for services to start...")
    time.sleep(10)
    
    # Check service status
    result = run_command("docker-compose ps")
    print("✅ Services started!")
    print("\n📊 Access points:")
    print("- Main Analysis: http://localhost:8080")
    print("- Jupyter Lab: http://localhost:8888")
    print("- Dashboard: http://localhost:8501")
    print("- API: http://localhost:8082")
    
    return True


def stop_services():
    """Stop all services"""
    print("🛑 Stopping spatial transcriptomics services...")
    
    result = run_command("docker-compose down")
    if isinstance(result, subprocess.CalledProcessError):
        return False
    
    print("✅ Services stopped!")
    return True


def view_logs():
    """View service logs"""
    print("📋 Viewing service logs...")
    
    result = run_command("docker-compose logs -f --tail=100")
    return not isinstance(result, subprocess.CalledProcessError)


def run_analysis(data_path=None, output_dir=None):
    """Run spatial analysis in container"""
    print("🧬 Running spatial transcriptomics analysis...")
    
    cmd = "docker-compose exec spatial-analysis python scripts/run_full_analysis.py"
    
    if data_path:
        cmd += f" --data {data_path}"
    if output_dir:
        cmd += f" --output {output_dir}"
    
    result = run_command(cmd)
    return not isinstance(result, subprocess.CalledProcessError)


def run_tests():
    """Run tests in container"""
    print("🧪 Running tests in container...")
    
    commands = [
        "docker-compose exec spatial-analysis python -m pytest tests/ -v",
        "docker-compose exec spatial-analysis python -c 'from src.clustering.cluster import *; print(\"✅ Clustering import successful\")'",
        "docker-compose exec spatial-analysis python -c 'from src.biomarkers.test_fullgene_analysis import *; print(\"✅ Biomarkers import successful\")'",
        "docker-compose exec spatial-analysis python -c 'from src.annotation.annotation_enhanced import *; print(\"✅ Annotation import successful\")'"
    ]
    
    for cmd in commands:
        result = run_command(cmd, check=False)
        if isinstance(result, subprocess.CalledProcessError):
            print(f"❌ Test failed: {cmd}")
            return False
    
    print("✅ All tests passed!")
    return True


def cleanup():
    """Clean up Docker resources"""
    print("🧹 Cleaning up Docker resources...")
    
    commands = [
        "docker-compose down -v",
        "docker system prune -f",
        "docker volume prune -f"
    ]
    
    for cmd in commands:
        run_command(cmd, check=False)
    
    print("✅ Cleanup completed!")


def status():
    """Check service status"""
    print("📊 Service Status:")
    
    commands = [
        "docker-compose ps",
        "docker stats --no-stream --format 'table {{.Container}}\\t{{.CPUPerc}}\\t{{.MemUsage}}'"
    ]
    
    for cmd in commands:
        run_command(cmd, check=False)


def shell_access(service="spatial-analysis"):
    """Access shell in container"""
    print(f"🐚 Accessing shell in {service} service...")
    
    cmd = f"docker-compose exec {service} /bin/bash"
    subprocess.run(cmd, shell=True)


def main():
    parser = argparse.ArgumentParser(description="Docker utilities for spatial transcriptomics pipeline")
    
    parser.add_argument('command', choices=[
        'build', 'start', 'stop', 'logs', 'test', 'cleanup', 
        'status', 'shell', 'run', 'help'
    ], help='Command to execute')
    
    parser.add_argument('--service', default='spatial-analysis',
                       help='Service name for shell access')
    parser.add_argument('--data', help='Data path for analysis')
    parser.add_argument('--output', help='Output directory for analysis')
    
    args = parser.parse_args()
    
    if args.command == 'help':
        parser.print_help()
        print("\n📚 Usage Examples:")
        print("  python scripts/docker_utils.py build")
        print("  python scripts/docker_utils.py start")
        print("  python scripts/docker_utils.py run --data ./data/sample.h5ad")
        print("  python scripts/docker_utils.py test")
        print("  python scripts/docker_utils.py shell --service jupyter")
        print("  python scripts/docker_utils.py stop")
        return
    
    try:
        if args.command == 'build':
            success = build_containers()
        elif args.command == 'start':
            success = start_services()
        elif args.command == 'stop':
            success = stop_services()
        elif args.command == 'logs':
            success = view_logs()
        elif args.command == 'test':
            success = run_tests()
        elif args.command == 'cleanup':
            cleanup()
            success = True
        elif args.command == 'status':
            status()
            success = True
        elif args.command == 'shell':
            shell_access(args.service)
            success = True
        elif args.command == 'run':
            success = run_analysis(args.data, args.output)
        else:
            parser.print_help()
            success = False
        
        if not success:
            sys.exit(1)
            
    except KeyboardInterrupt:
        print("\n⚠️  Operation interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"❌ Error: {e}")
        sys.exit(1)


if __name__ == '__main__':
    main()