F. Course Project Architecture
Catalogs
Dev
Small subset of
prod
Stage
Larger subset of
prod
Unit
Tests
Workflow
+ Integration Tests
Spark
Declarative
Pipeline
Deliverable
Data
Visualization
Prod
Daily CSV files
EXPAND FOR ADDITIONAL NOTES
7 Details
Now that we have an understanding of our project, our data, and how to isolate environments, let's dive into the project setup.
In this project we will create a catalog for each environment: dev, stage, and prod.
The dev catalog will contain a small, static subset of our production data, used for development and initial testing.
The stage catalog will hold a larger subset of production data, enabling more comprehensive testing as we move through our CI/CD process.
Finally, the prod catalog will contain the live production data that we rely on for final operations.
Our workflow starts by developing on the dev data, running unit and integration tests as we progress through the pipeline. The pipeline is set up with Databricks Lakeflow Jobs, which execute the unit tests, Spark Declarative pipeline, and final visualizations.
As we test the pipeline through each stage, we will ensure everything is functioning correctly before deploying to production.
Conclusion
• Planning the project starts with the deliverable: visualizing health data from daily CSV files through bronze, silver, and gold tables.
• Development, staging, and production environments can be isolated using workspaces, storage, and Unity Catalog access controls.
• The course project architecture connects catalogs, workflow tests, Spark Declarative Pipeline, and data visualization.
