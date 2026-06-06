@echo off
REM Batch script to push project to GitHub

REM Initialize git repository if not already initialized
if not exist ".git" (
    echo Initializing git repository...
    git init
)

REM Add remote repository
echo Adding remote repository...
git remote add origin https://github.com/namannnt/gan-project.git 2>nul
if errorlevel 1 (
    git remote set-url origin https://github.com/namannnt/gan-project.git
)

REM Add all files
echo Adding all files...
git add .

REM Commit changes
echo Creating commit...
git commit -m "Initial commit: GAN-based privacy-preserving synthetic data generation project"

REM Rename branch to main if needed
echo Setting branch to main...
git branch -M main

REM Push to GitHub
echo Pushing to GitHub...
git push -u origin main

echo Done! Project pushed to GitHub.
pause
