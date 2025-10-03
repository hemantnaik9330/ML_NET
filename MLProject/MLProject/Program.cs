using Microsoft.ML;

namespace MLProject
{
    internal class Program
    {
        static void Main(string[] args)
        {
            Console.WriteLine("Hello");
            var context = new MLContext();

            // 2. Load Data (update your file path here)
            var data = context.Data.LoadFromTextFile<StudentData>(
                path: @"D:\Hemant\workdir\ML_NET\MLProject\student-data.csv",
                hasHeader: false,
                separatorChar: ',');


            // 3. Define the pipeline
            var pipeline = context.Transforms
          .Concatenate("Features", nameof(StudentData.StudyHours), nameof(StudentData.Attendance))
          .Append(context.BinaryClassification.Trainers.SdcaLogisticRegression(
              new Microsoft.ML.Trainers.SdcaLogisticRegressionBinaryTrainer.Options
              {
                  MaximumNumberOfIterations = 10
              }));


            Console.WriteLine("Training started...");
            // 4. Train the model
            var model = pipeline.Fit(data);
            Console.WriteLine("Training completed.");


            // 5. Create prediction engine (for single prediction)
            var predictor = context.Model.CreatePredictionEngine<StudentData, StudentPrediction>(model);


            // 6. Create sample input
            var newStudent = new StudentData
            {
                StudyHours = 4,
                Attendance = 50
            };


            // 7. Predict
            var result = predictor.Predict(newStudent);


            // 8. Output result
            Console.WriteLine($"Study Hours: {newStudent.StudyHours}, Attendance: {newStudent.Attendance}");
            Console.WriteLine($"Will Pass: {result.Passed}, Probability: {result.Probability:P2}");
        }
    }
}
