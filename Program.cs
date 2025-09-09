using LangChain.Databases.Sqlite;
using LangChain.DocumentLoaders;
using LangChain.Extensions;
using LangChain.Providers;
using LangChain.Providers.Ollama;



#region Configuration

//------OLLAMA SETUP------
// Ollama must be running locally. See https://ollama.com/docs/quickstart
// OllamaProvider provider = new OllamaProvider("http://localhost:11434");
OllamaProvider ollamaProvider = new OllamaProvider();

// Setup the embedding model. See https://ollama.com/docs/models for available models
OllamaEmbeddingModel ollamaModel = new OllamaEmbeddingModel(ollamaProvider, id: "all-minilm");

// Setup the ollama chat model
OllamaChatModel ollamaLLM = new OllamaChatModel(ollamaProvider, id: "llama3");

//------Vector databasew------
// sqlite vector database
SqLiteVectorDatabase vectorDatabase = new SqLiteVectorDatabase(dataSource: "vectors.db");

#endregion

#region Varaible Constant

string collectionName = "dotnet";

//set url sample doc to load
string url = "https://raw.githubusercontent.com/dotnet-architecture/eBooks/main/current/microservices/NET-Microservices-Architecture-for-Containerized-NET-Applications.pdf";

// Prompt/Requete
string prompt_question = "What products can work on top of RabbitMQ?";


#endregion


using var http = new HttpClient();
// load sample pdf from url 
var pdfBytes = await http.GetByteArrayAsync(url);
// set stream  
using MemoryStream pdfStream = new MemoryStream(pdfBytes);

// Add documents to the vector database from the PDF stream
LangChain.Databases.IVectorCollection vectorCollection =
    await vectorDatabase.AddDocumentsFromAsync<PdfPigPdfLoader>(
            ollamaModel,        // Used ollama model to convert text to embeddings
            dimensions: 1536,   // Should be 1536 for TextEmbeddingV3SmallModel
                                //dimensions: 384/for all-MiniLM- 384 dimensions
            dataSource: new DataSource
            {
                // set data source type to stream
                Type = DataSourceType.Stream,
                // set stream value 
                Stream = pdfStream,
            },

            // set collection name
            collectionName: collectionName,

            textSplitter: null,

            //add custom metadata
            behavior: AddDocumentsToDatabaseBehavior.OverwriteExistingCollection
        );


// Retrieve similar documents from the vector database
IReadOnlyCollection<Document> similarDocuments =
    await vectorCollection.GetSimilarDocuments(
                                    ollamaModel,     // Ollama Model
                                    prompt_question,     // the prompt
                                    amount: 5);

Console.WriteLine("Similar Documents:");
foreach (Document document in similarDocuments)
{
    Console.WriteLine(document);
}

// LLM (running locally via Ollama) generates a grounded, context-aware response.
// repsonse using the Ollama model and the similar documents as context
ChatResponse ollamaResponse = await ollamaLLM.GenerateAsync(
    $"""
     Use the following pieces of context to answer the question at the end.
     If the answer is not in context then just say that you don't know, don't try to make up an answer.
     Keep the answer as short as possible.

     {similarDocuments.AsString()}

     Question: {prompt_question}
     Helpful Answer:
     """);

Console.WriteLine($"LLM answer: {ollamaResponse}");