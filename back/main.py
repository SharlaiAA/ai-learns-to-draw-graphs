import uvicorn as uv
from fastapi import FastAPI
from fastapi.responses import Response
from network import train_and_draw
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=['http://localhost:3000'],
    allow_credentials=True,
    allow_methods=['*'],
    allow_headers=['*']
)

@app.get('/{num_neurons}/{num_epochs}/{learning_rate}')
async def main(num_neurons : int, num_epochs : int, learning_rate : float):
    return Response(content=train_and_draw(num_neurons, num_epochs, learning_rate), media_type='image/png')



if __name__ == '__main__':
    uv.run(app, host='0.0.0.0', port=5000)