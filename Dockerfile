FROM python:3.11-slim

WORKDIR /app


COPY requirements.txt .
# move above everything as this is not likely to change and thus will not take time reinstalling if we change anything in src
# no change dir -> tells pip not to store its download cache inside image (keeps image smaller)
RUN pip install --no-cache-dir -r requirements.txt

COPY src ./src
COPY models ./models
COPY config ./config
EXPOSE 5000

# start the application using gunicorn, switch to src directory, bind to all interfaces on port 5000, and specify the app module and app object to run
CMD ["gunicorn", "--chdir", "src", "--bind", "0.0.0.0:5000", "app:app"]

