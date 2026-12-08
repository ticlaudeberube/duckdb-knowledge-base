# Course Project Architecture

## Catalogs

* Dev: Small subset of prod data for development and initial testing
* Stage: Larger subset of prod data for comprehensive testing
* Prod: Live production data for final operations

## Workflow

* Develop on dev data
* Run unit and integration tests
* Execute Spark Declarative pipeline
* Final visualizations

## Deliverable

* Visualize health data from daily CSV files through bronze, silver, and gold tables

## Conclusion

* Planning starts with deliverable: visualizing health data
* Isolate environments using workspaces, storage, and Unity Catalog access controls
* Connect catalogs, workflow tests, Spark Declarative Pipeline, and data visualization
