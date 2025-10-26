#!/usr/bin/env python3
"""
Main entry point for the Perplexia AI application.

Usage:
    python run.py --week 1 --mode part1
    python run.py --week 1 --mode part2
    python run.py --week 1 --mode part3
    python run.py --week 1 --mode part1 --solution
"""

import argparse
from perplexia_ai.app import create_demo

def main():
    parser = argparse.ArgumentParser(description="Run Perplexia AI application")
    parser.add_argument("--week", type=int, default=1, help="Week number (currently only 1 is supported)")
    parser.add_argument("--mode", type=str, default="part1", choices=["part1", "part2", "part3"], 
                       help="Mode to run (part1, part2, or part3)")
    parser.add_argument("--solution", action="store_true", 
                       help="Use solution code instead of student code")
    
    args = parser.parse_args()
    
    # Create and launch the demo
    demo = create_demo(week=args.week, mode_str=args.mode, use_solution=args.solution)
    demo.launch()

if __name__ == "__main__":
    main()
