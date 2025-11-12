<a name="readme-top"></a>

# 

https://gist.github.com/bell-kevin/d68176bb33e214e674b80455f3a2fd56 
 
Movie Recommendation Engine

Gist: You are going to create a movie recommendation engine that is similar to Netflix's.

You can use any file as long it has the minimum data. The following are file that you can use:

    movies.csv 

Download movies.csv 
movies_description.csv

    Download movies_description.csv
    Or you can download one with the necessary data from the Internet
    Or you can download the data yourself (see below)

Description:

    movieId (key in the data).
    title (has both the title and the year).
    genres (has one or many genres [categories] that the movie fits in).
    the imdbId (this relates to the pages in the website www.imdb.com . For example, "Toy Story" has an imdbId of "114709", which translates to "http://www.imdb.com/title/tt0114709/

    The image of the poster on imdb is in the

<div class="poster">

portion of the html.

 

You can also use movie database that you would like as long as it has genres and year at a minimum.

I also have several hundred thousand movies that I have information about. My information already has the poster image, plot information, movie title, amount earned in the US, and several other attributes. Just contact me if you are interested.
 
Requirements

Create a program with the following requirements:

    At the start recommend 10 random movies.
    Have a search feature where the user can search for movies based on year or movie title.
    Let the user select movies. Keep track of all the movies that the user selects. Show what the user has selected somewhere (e.g. as a small list or just printed to the console).
    After each selection show recommendations based on past selections (based on the list - see above point).
    Show recommendations based on year, words in the title, and genre (category).
    Each time you show a movie recommendation also show the title of the movie.
    Use at a minimum the K Nearest Neighbor algorithm to suggest movies.

 
K Nearest Neighbor algorithm requirements

When making your recommendations use k=10 (for 10 movies).

Based on previous selections of the user, use one or more of the following as input to your algorithm:

    Words in the title,
    The year the movie was released,
    All of the genres (categories) listed for the film,
    Description,
    Etc.

 
Search Requirements

You must have as a minimum the ability for the user to search for a film and clear the search results.

For example, suppose that you have your 10 recommendations displayed, and also allow the user to search for a particular movie.

When the user searches for a movie (based only on the movie title) then display the results like you normally do with movie recommendations. If the user searches for something (e.g. "Toy") and there are more than 10 results (e.g. 20 results), then you must show at least (as a minimum) 10 of these (you may show more if you want). If there are fewer than 10 results then just show those.

For example, the search for "Toy Story" should result in multiple results (e.g. "Toy Story," "Toy Story 2," etc.). However, it will have fewer than 10 results, so show all of them.

At this point, the user should be able to select any of the shown results as they would normally do with any other movie recommendations.

If the user clears the search results then show the 10 movies that were being recommended previously.

 
Grading

You will submit a video of your recommendation. 

Or, if you are able to come to me in person, you can do that as an alternative. Just make sure to come to me before the deadline.

In your video go through every part of the rubric. If your video does not mention it then I will assume that that part of the rubric should be a zero.

Please make your videos as short as possible. 

Submitting a link is also preferable.

 
Extra Credit

You can earn 15 points extra credit with the following requirements:

    All other parts of the assignment already work 100%.
    Every time you show a movie recommendation you also show the IMDB rating and IMDB poster along with the movie title.

Movie Recommendation Engine		
Movie Recommendation Engine
Criteria	Ratings	Pts
At start up, the program displays 10 random movies. These are 10 different random movies every time the program starts.
	
15 pts
Full Marks
0 pts
No Marks
	
/ 15 pts
The user can search for a particular movie. If there are more than 10 results then a minimum of 10 are shown. However, if there are fewer than 10 results then only those are displayed.
	
15 pts
Full Marks
0 pts
No Marks
	
/ 15 pts
After a search (and before a selection of the resulting movies) the user is able to clear the search results and see the movies that were previously recommended again.
	
15 pts
Full Marks
0 pts
No Marks
	
/ 15 pts
A list of previous selections is shown somewhere (e.g. in a GUI, console, etc.). This is updated every time that a new selection is made.
	
15 pts
Full Marks
0 pts
No Marks
	
/ 15 pts
K Nearest Neighbor at a minimum is used to make movie recommendations. The algorithm uses words in the title, year released, and/or all the genres (categories) for the films in the file.
	
40 pts
Full Marks
0 pts
No Marks
	
/ 40 pts
(15 points extra credit) Each time a movie is displayed it shows the following: movie title, IMDB rating, and IMDB poster (image).
	
0 pts
Full Marks
0 pts
No Marks
	
/ 0 pts
Total Points: 0

Choose a submission type


<p align="right"><a href="#readme-top">back to top</a></p>
