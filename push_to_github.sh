#!/bin/bash

# Initialize git repository if not already initialized
if [ ! -d ".git" ]; then
    echo "Initializing git repository..."
    git init
fi

# Add remote repository
echo "Adding remote repository..."
git remote add origin https://github.com/namannnt/gan-project.git 2>/dev/null || git remote set-url origin https://github.com/namannnt/gan-project.git

# Add all files
echo "Adding all files..."
git add .

# Commit changes
echo "Creating commit..."
git commit -m "Initial commit: GAN-based privacy-preserving synthetic data generation project"

# Rename branch to main if needed
echo "Setting branch to main..."
git branch -M main

# Push to GitHub
echo "Pushing to GitHub..."
git push -u origin main

echo "Done! Project pushed to GitHub."
