// Pipeline equivalent a .github/workflows/ci.yml
// Prerequis sur l'agent Jenkins (Linux) : git, python3 (3.12+) avec venv, docker
pipeline {
    agent any

    triggers {
        // Jenkins interroge le depot toutes les 2 minutes environ et ne lance
        // un build que s'il y a un nouveau push. Fonctionne sur un Jenkins local,
        // que GitHub ne peut pas joindre par webhook.
        pollSCM('H/2 * * * *')
    }

    options {
        timeout(time: 20, unit: 'MINUTES')
        disableConcurrentBuilds()
    }

    environment {
        IMAGE      = "faillite-api:${env.BUILD_NUMBER}"
        CONTENEUR  = "faillite-api-${env.BUILD_NUMBER}"
        VERSION_CI = "${env.GIT_COMMIT}"
    }

    stages {
        stage('Installation') {
            steps {
                sh '''
                    python3 -m venv venv
                    venv/bin/pip install --quiet -r requirements-dev.txt
                '''
            }
        }
        stage('Entrainement') {
            steps { sh 'venv/bin/python -m ci.entrainer_ci' }
        }
        stage('Tests') {
            steps { sh 'venv/bin/python -m pytest -v --junitxml=resultats-tests.xml' }
            post { always { junit 'resultats-tests.xml' } }
        }
        stage('Image Docker') {
            steps { sh 'docker build -f docker/Dockerfile -t $IMAGE .' }
        }
        stage('API dans le conteneur') {
            steps {
                sh '''
                    docker run -d --name $CONTENEUR $IMAGE
                    docker exec -i $CONTENEUR python - < ci/verifier_conteneur.py
                '''
            }
        }
    }

    post {
        always { sh 'docker rm -f $CONTENEUR || true' }
        success { echo 'Pipeline reussi' }
        failure { echo 'Pipeline en echec : voir la premiere etape rouge' }
    }
}
