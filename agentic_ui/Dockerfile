
# pull official base image
FROM node:20.19.0-alpine

# set working directory
WORKDIR /app

# add `/app/node_modules/.bin` to $PATH
ENV PATH=/app/node_modules/.bin:$PATH

# install app dependencies
COPY package*.json ./

RUN npm install

# add app
COPY . ./

# Production: build once, then serve built assets.
CMD ["sh", "-c", "npm run build && npm run preview -- --host 0.0.0.0 --port 5173"]

